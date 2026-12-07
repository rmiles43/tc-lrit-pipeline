import numpy as np, glob, os
from scipy.optimize import minimize
exec(open('fit.py').read().split('Yd,Yb=0.5,0.7')[0])
eD={};eI={}
for line in open('6c048959-SPARC_Lelli2016c.mrt').read().splitlines()[98:]:
    p=line.split()
    if len(p)>=18: eD[p[0]]=float(p[3]); eI[p[0]]=float(p[6])
rho_c=2.775e11*0.674**2/1e9
def nfwM(r,M200):
    h=0.674; c=10**(0.905-0.101*np.log10(M200/(1e12/h)))
    r200=(3*M200/(4*np.pi*200*rho_c))**(1/3); rs=r200/c
    m=lambda x:np.log(1+x)-x/(1+x); return M200*m(r/rs)/m(c)
def load(name):
    d=np.loadtxt('rot/%s_rotmod.dat'%name); ok=(d[:,0]>0)&(d[:,2]>0); return d[ok]
def model(p,name,d,kind,floor=0.0,rmin=0.0,freeYb=False):
    t=tab[name]
    lYd,lfD,inc=p[0],p[1],p[2]; lYb=p[3] if freeYb else lYd+np.log10(1.4)
    Yd,Yb,fD=10**lYd,10**lYb,10**lfD
    if not (10<inc<=90.0001): return 1e12,None
    r=d[:,0]*fD; sfac=np.sin(np.radians(t['inc']))/np.sin(np.radians(inc))
    v=d[:,1]*sfac; ev=np.sqrt((d[:,2]*sfac)**2+floor**2)
    vb2=fD*(np.sign(d[:,3])*d[:,3]**2+Yd*d[:,4]**2+Yb*d[:,5]**2)
    gb=np.maximum(vb2,1e-6)/r
    if kind=='TC': vp=np.sqrt(g_tc(gb)*r)
    elif kind=='PL': vp=np.sqrt(g_pl(gb)*r)
    else:
        lM=float(np.clip(p[4 if freeYb else 3],7.0,13.5))
        Mb=Yd*t['L']*fD**2+1.33*t['MHI']*fD**2; cap=5.36*Mb
        Mph=np.minimum((g_tc(gb)-gb)*r**2/G,cap)
        rr=np.logspace(-2,3,200); Mn=nfwM(rr,10**lM)
        rc=np.interp(cap,Mn,rr) if Mn[-1]>cap else 1e9
        left=np.maximum(nfwM(r,10**lM)-nfwM(np.minimum(r,rc),10**lM),0)
        vp=np.sqrt(G*(gb*r**2/G+Mph+left)/r)
    m=d[:,0]>=rmin
    c=np.sum(((vp-v)/ev)[m]**2)
    pr=((lYd-np.log10(0.5))/0.1)**2+(lfD/np.log10(1+eD[name]/t['D']))**2+((inc-t['inc'])/max(eI[name],1))**2
    if freeYb: pr+=((lYb-np.log10(0.7))/0.1)**2
    return c+pr,(vp,v,ev,gb,r)
def fit(name,kind,**kw):
    d=load(name); t=tab[name]; best=(np.inf,None)
    x0s=[[np.log10(0.5),0,t['inc']]]
    if kw.get('freeYb'): x0s=[x+[np.log10(0.7)] for x in x0s]
    if kind=='CAP': x0s=[x+[lM] for x in x0s for lM in (9.5,10.5,11.5,12.5)]
    for x0 in x0s:
        r=minimize(lambda p:model(p,name,d,kind,**{k:v for k,v in kw.items()})[0],x0,method='Nelder-Mead',options={'maxiter':3000,'xatol':1e-4,'fatol':1e-3})
        if r.fun<best[0]: best=(r.fun,r.x)
    return best,len(d)
if __name__=="__main__":
    names=[n for n in tab if tab[n]['Q']<3 and tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
    out=[]
    for n in names:
        row=[n]
        for k in ['TC','PL','CAP']:
            (c,x),N=fit(n,k); row+= [c,x]
        row.append(N); out.append(row)
    np.save('marg.npy',np.array(out,dtype=object),allow_pickle=True)
    o=np.array(out,dtype=object); N=o[:,7].astype(float)
    for j,lab,npar in [(1,'TC',3),(3,'PL',3),(5,'CAP',4)]:
        c=o[:,j].astype(float); red=c/np.maximum(N-npar,1)
        print("%-4s chi2=%7.0f median red=%.2f frac<2=%.2f frac<1.5=%.2f BIC=%.0f"%(lab,c.sum(),np.median(red),np.mean(red<2),np.mean(red<1.5),c.sum()+npar*np.log(N).sum()))
