"""Variants of the matched SPARC comparison (ic2): free bulge M/L, global a0, inclination cut."""
import numpy as np, os, sys, time
from multiprocessing import Pool
src=open('ic2.py').read(); src=src[:src.index("if __name__=='__main__'")]
exec(src)
A0BASE=0.862e-10*3.086e19/1e6
LCAP=float(os.environ.get('LCAP','0.8'))
WK=os.environ.get('WK','D')
_y2,_g2=lawH(WK,L=LCAP)
def make_tc(a0fac):
    A=A0BASE*a0fac; return lambda gb: A*np.interp(gb/A,_y2,_g2)
def model3(p,n,d,kind,freeb,gtc):
    t=tab[n]; lYd,lfD,inc=p[:3]; i=3
    if freeb: lYb=p[3]; i=4
    else: lYb=lYd+np.log10(1.4)
    if not (10<inc<=90.0001) or abs(lfD)>0.6 or not (-1.5<lYd<0.7) or not (-1.5<lYb<0.9): return 1e12
    Yd,Yb,fD=10**lYd,10**lYb,10**lfD
    r=d[:,0]*fD; sfac=np.sin(np.radians(t['inc']))/np.sin(np.radians(inc))
    v=d[:,1]*sfac; ev=np.sqrt((d[:,2]*sfac)**2+(FR*v)**2)
    vb2=fD*(np.sign(d[:,3])*d[:,3]**2+Yd*d[:,4]**2+Yb*d[:,5]**2)
    if kind=='tc':
        gb=np.maximum(vb2,1e-6)/r; vp=np.sqrt(gtc(gb)*r)
    else:
        lM,lc=p[i],p[i+1]
        if not (6<lM<14.5) or not (-0.5<lc<2): return 1e12
        vp=np.sqrt(np.maximum(vb2+nfw_v2(r,lM,lc),1e-6))
    c=np.sum(((vp-v)/ev)**2)
    pr=((lYd-np.log10(0.5))/0.1)**2+((lfD)/np.log10(1+M.eD[n]/t['D']))**2+((inc-t['inc'])/max(M.eI[n],1))**2
    if freeb: pr+=((lYb-np.log10(0.7))/0.1)**2
    if kind=='shmr':
        pr+=((p[i+1]-cM(p[i]))/0.11)**2
        lMs=np.log10(max(Yd*t['L']*fD**2,1e5)); pr+=((p[i]-np.interp(lMs,_lms,_lmh))/0.2)**2
    return c+pr
def job3(args):
    n,kind,freeb,a0fac,nst=args; d=M.load(n); t=tab[n]; best=(np.inf,None)
    gtc=make_tc(a0fac)
    freeb = freeb and np.any(d[:,5]>0)
    ys=(np.log10(0.3),np.log10(0.5),np.log10(0.8))[:nst]
    nuis=[[ly,lf,t['inc']]+([ly+0.15] if freeb else []) for ly in ys for lf in (-0.05,0.05)]
    halo=[[]] if kind=='tc' else [[lM,lc] for lM in (9.5,10.5,11.5,12.5) for lc in (0.6,1.0,1.4)]
    f=lambda p: model3(p,n,d,kind,freeb,gtc)
    for a in nuis:
        for b in halo:
            r=minimize(f,a+b,method='Nelder-Mead',options={'maxiter':6000,'xatol':1e-5,'fatol':1e-4})
            r=minimize(f,r.x,method='Nelder-Mead',options={'maxiter':6000,'xatol':1e-5,'fatol':1e-4})
            if r.fun<best[0]: best=(r.fun,r.x)
    return (n,best[0],len(d),int(freeb))
names=[n for n in tab if tab[n]['Q']<3 and tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
if __name__=='__main__':
    kind=sys.argv[1]; freeb=sys.argv[2]=='1'; a0fac=float(sys.argv[3]); sub=sys.argv[4]; nst=int(sys.argv[5]) if len(sys.argv)>5 else 3
    nm=names if sub=='all' else [n for n in names if np.any(M.load(n)[:,5]>0)]
    t0=time.time()
    with Pool(2) as p: res=p.map(job3,[(n,kind,freeb,a0fac,nst) for n in nm],chunksize=1)
    tag=f'ic3_{kind}_b{int(freeb)}_a{a0fac}_{sub}'+('' if (LCAP==0.8 and WK=='D') else f'_L{LCAP}_{WK}')
    np.save(tag+'.npy',np.array(res,dtype=object),allow_pickle=True)
    c=np.array([r[1] for r in res],float)
    print(tag,'n',len(res),'chi2',round(c.sum(),1),'min',round((time.time()-t0)/60,1),flush=True)
