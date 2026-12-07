"""Matched SPARC comparison: same nuisance (Y, D, i with catalogue priors), same 3% fractional floor,
same multi-start optimiser for every model. kind: tc | nfw | shmr"""
import numpy as np, os, sys
from multiprocessing import Pool
from scipy.optimize import minimize
exec(open('latfit.py').read().split("if __name__")[0])
exec(open('hyb.py').read().rsplit("if __name__",1)[0].split("\n",2)[2])
import marg as M
G=M.G; tab=M.tab; rho_c=M.rho_c; h=0.674
FR=float(os.environ.get('FRAC','0.03'))
HRESC=os.environ.get('HRESC','0')=='1'
_fD={}
for _l in open('6c048959-SPARC_Lelli2016c.mrt').read().splitlines()[98:]:
    _p=_l.split()
    if len(_p)>=18:
        try: _fD[_p[0]]=int(_p[4])
        except ValueError: pass
yy,gg=lawH('D',L=0.8); A0=0.862e-10*3.086e19/1e6
g_tc=lambda gb: A0*np.interp(gb/A0,yy,gg)
_lmh=np.linspace(9,14.5,2201); _M=10**_lmh; _lms=np.log10(2*0.0351*_M/((_M/10**11.59)**-1.376+(_M/10**11.59)**0.608))
cM=lambda lM: 0.905-0.101*(lM-np.log10(1e12/h))
def nfw_v2(r,lM,lc):
    M200=10**lM; c=10**lc; r200=(3*M200/(4*np.pi*200*rho_c))**(1/3); rs=r200/c
    m=lambda x:np.log(1+x)-x/(1+x); return G*M200*m(r/rs)/m(c)/r
def model(p,n,d,kind):
    t=tab[n]; lYd,lfD,inc=p[:3]
    if not (10<inc<=90.0001) or abs(lfD)>0.6 or not (-1.5<lYd<0.7): return 1e12
    Yd,Yb,fD=10**lYd,10**lYd*1.4,10**lfD
    r=d[:,0]*fD; sfac=np.sin(np.radians(t['inc']))/np.sin(np.radians(inc))
    v=d[:,1]*sfac; ev=np.sqrt((d[:,2]*sfac)**2+(FR*v)**2)
    vb2=fD*(np.sign(d[:,3])*d[:,3]**2+Yd*d[:,4]**2+Yb*d[:,5]**2)
    if kind=='tc':
        gb=np.maximum(vb2,1e-6)/r; vp=np.sqrt(g_tc(gb)*r)
    else:
        lM,lc=p[3],p[4]
        if not (6<lM<14.5) or not (-0.5<lc<2): return 1e12
        vp=np.sqrt(np.maximum(vb2+nfw_v2(r,lM,lc),1e-6))
    c=np.sum(((vp-v)/ev)**2)
    l0=np.log10(73/67.4) if (HRESC and _fD.get(n)==1) else 0.0
    pr=((lYd-np.log10(0.5))/0.1)**2+((lfD-l0)/np.log10(1+M.eD[n]/t['D']))**2+((inc-t['inc'])/max(M.eI[n],1))**2
    if kind=='shmr':
        pr+=((p[4]-cM(p[3]))/0.11)**2
        lMs=np.log10(max(Yd*t['L']*fD**2,1e5)); pr+=((p[3]-np.interp(lMs,_lms,_lmh))/0.2)**2
    return c+pr
def job(args):
    n,kind=args; d=M.load(n); t=tab[n]; best=(np.inf,None)
    l0=np.log10(73/67.4) if (HRESC and _fD.get(n)==1) else 0.0
    nuis=[[ly,lf+l0,t['inc']] for ly in (np.log10(0.3),np.log10(0.5),np.log10(0.8)) for lf in (-0.05,0.05)]
    halo=[[]] if kind=='tc' else [[lM,lc] for lM in (9.5,10.5,11.5,12.5) for lc in (0.6,1.0,1.4)]
    f=lambda p: model(p,n,d,kind)
    for a in nuis:
        for b in halo:
            r=minimize(f,a+b,method='Nelder-Mead',options={'maxiter':6000,'xatol':1e-5,'fatol':1e-4})
            r=minimize(f,r.x,method='Nelder-Mead',options={'maxiter':6000,'xatol':1e-5,'fatol':1e-4})   # restart
            if r.fun<best[0]: best=(r.fun,r.x)
    return (n,best[0],len(d))
if __name__=='__main__':
    kind=sys.argv[1]
    names=[n for n in tab if tab[n]['Q']<3 and tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
    with Pool(2) as p: res=p.map(job,[(n,kind) for n in names],chunksize=1)
    np.save(f'ic2_{kind}_f{FR}'+('_H' if HRESC else '')+'.npy',np.array(res,dtype=object),allow_pickle=True)
    c=np.array([r[1] for r in res],float); N=np.array([r[2] for r in res],float)
    print(kind,'FRAC',FR,'n',len(res),'chi2',round(c.sum(),1),'Npts',int(N.sum()),flush=True)
