import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, os, sys, time
sys.path.insert(0,WORK+'/xr'); import v1sim as V
import localrule as L
from scipy.optimize import brentq
T=L.T; G=T.G
best=dict((n,b['tc'][1]) for n,b in np.load('localrule2.npy',allow_pickle=True))
def build(name,Yd):
    d=np.loadtxt('rot/%s_rotmod.dat'%name); d=d[(d[:,0]>0)&(d[:,2]>0)]
    R,Vo,eV,Vg,Vd,Vb=d[:,0],d[:,1],d[:,2],d[:,3],d[:,4],d[:,5]
    vb2=Vg*np.abs(Vg)+Yd*Vd*np.abs(Vd)+0.7*Vb*np.abs(Vb); vtc=np.sqrt(T.law(np.maximum(vb2,1e-3)/R)*R)
    Ms=L.info[name]['L']*0.5; Mbtot=max(Ms+1.33*L.info[name]['MHI'],np.max(vb2*R/G))
    Mh=T.Mh_of(Ms); c=10**(0.905-0.101*np.log10(Mh*T.h/1e12))
    R200=(3*Mh/(4*np.pi*200*T.rho_c))**(1/3); rs=R200/c; m=lambda x: np.log(1+x)-x/(1+x)
    r=np.logspace(-1.5,np.log10(3*R200),900)
    Mbr=np.interp(r,R,np.maximum(vb2,0)*R/G,left=0,right=np.max(vb2*R/G)); Mbr=np.where(r>R[-1],Mbtot-(Mbtot-np.max(vb2*R/G))*np.exp(-(r-R[-1])/R[-1]),Mbr); Mbr=np.maximum.accumulate(Mbr)
    Mdm=T.fc*Mh*m(r/rs)/m(c)
    rf=np.array([brentq(lambda x: x*(np.interp(x,r,Mbr)+np.interp(ri,r,Mdm))-ri*np.interp(ri,r,Mdm/T.fc),1e-5,ri*5+1) for ri in r]); Mdm=np.interp(r,rf,Mdm)
    Mtc=T.law(G*np.maximum(Mbr,1)/r**2)*r**2/G
    S=dict(r=r,Mdm=Mdm,Mb=Mbr,Mtc=Mtc,Mph=Mtc-Mbr,R200=R200)
    return R,Vo,eV,vtc,S
out=[]; t0=time.time()
for n,Y in best.items():
    R,Vo,eV,vtc,S=build(n,Y)
    o=V.run(S,0.54,P=V.prep(S,N=3000),steps=40)
    sv=np.interp(R,o['grid'],o['Msurv']); Mph_w=np.interp(o['rw'],S['r'],S['Mph'])
    Mb_R=np.interp(R,S['r'],S['Mb'])
    v1=np.where(R<o['rw'],np.sqrt(vtc**2+G*sv/R),np.sqrt(G*(Mb_R+Mph_w+sv)/R))
    out.append((n,np.sum(((Vo-vtc)/eV)**2),np.sum(((Vo-v1)/eV)**2),o['rw'],R[-1],np.log10(v1[-1]/vtc[-1])))
np.save('v1sparc.npy',np.array(out,dtype=object),allow_pickle=True)
a=np.array([x[1:] for x in out],float)
print('time %.0fs; galaxies %d'%(time.time()-t0,len(a)))
print('chi2 (TC-best Upsilon): TC %.0f  V1 %.0f  delta %+.0f ; wall inside data for %d galaxies (their delta %+.0f)'%(a[:,0].sum(),a[:,1].sum(),a[:,1].sum()-a[:,0].sum(),(a[:,2]<a[:,3]).sum(),(a[:,1]-a[:,0])[a[:,2]<a[:,3]].sum()))
print('outermost dlog v (V1-TC): median %+.3f  16-84 %+.3f..%+.3f'%(np.median(a[:,4]),*np.percentile(a[:,4],[16,84])))
d=sorted([(x[2]-x[1],x[0],x[3],x[4]) for x in out])
print('worst:',['%s %+.0f wall=%.0f/Rlast=%.0f'%(n,dd,rw,rl) for dd,n,rw,rl in d[-6:]])
