import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import sys; sys.path.insert(0,WORK+'/xr/ad'); import adlaw as AL
KIND=sys.argv[1]
def setlaw(fac): AL.setlaw(0.90*fac,KIND)
import numpy as np, traffic2 as T, mwshape as W
sys.path.insert(0,WORK+'/xr')
G=T.G
base=list(W.data)
sats=[(64,5.8,1.45,'Fritz'),(100,7.5,1.0,'CMV22'),(273,14.3,3.4,'Fritz')]
def lmc_corr(d):
    out=[]
    for x,m,e,lab in d:
        f=1.0
        if lab in ('DESI1','H3'): f=0.85
        if lab=='DESI2' and x>=70: f=0.92
        out.append((x,m*f,e*f,lab))
    return out
sets={'A: as published + satellites':base+sats,'B: LMC-corrected halo stars + satellites':lmc_corr(base)+sats}
def setlaw_old(fac):
    Z=lambda D:1+D+D**6/729; Dg=np.logspace(-6,4,100001); X=Dg-Dg/Z(Dg); aD=0.9e-10/(1e6/3.0857e19)*fac
    T.law=lambda gN: aD*np.interp(gN/aD,X,Dg)
models={}
for fac,lab in [(0.862/0.9,'0.862'),(1.0,'0.90'),(1.111,'1.00')]:
    setlaw(fac)
    S=W.build(7.0e10,1e12,10,ac=False); models['TC a0=%s'%lab]=[(S['Mtc'],S['r'],'')]
    lst=[]
    for Mh in [0.9e12,1.0e12,1.2e12,1.35e12,1.5e12]:
        S=W.build(6.5e10,Mh,W.cD(Mh)); M,rw=W.v1mass(S); lst.append((M,S['r'],'M200=%.2g wall=%.0f'%(Mh,rw)))
    models['V1 a0=%s'%lab]=lst
setlaw(1.0)
lst=[]
for Mh in [0.8e12,1.0e12,1.2e12,1.5e12]:
    for c in [8,10,12,15]:
        S=W.build(6.5e10,Mh,c,ac=False); lst.append((S['Mb']+S['Mdm'],S['r'],'M200=%.2g c=%d'%(Mh,c)))
models['LCDM']=lst
def chi(M,r,d): return sum(((np.interp(x,r,M)/1e11-m)/e)**2 for x,m,e,_ in d)
for sname,d in sets.items():
    print('==',sname,'(%d points)'%len(d))
    for k,lst in models.items():
        b=min(lst,key=lambda t: chi(t[0],t[1],d)); M,r,info=b
        print('  %-11s chi2=%5.1f %-22s | M(<r)/1e11 at 50,100,150,200,273: %s'%(k,chi(M,r,d),info,' '.join('%5.2f'%(np.interp(x,r,M)/1e11) for x in (50,100,150,200,273))))
print('satellite data: M(<64)=5.8+-1.45, M(<100)=7.5+-1.0 (LMC-corrected), M(<273)=14.3+-3.4')
