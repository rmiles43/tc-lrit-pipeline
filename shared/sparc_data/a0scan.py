import numpy as np, sys
exec(open('latfit.py').read().split("if __name__")[0])
import xlaw
tabM={}
for line in open('6c048959-SPARC_Lelli2016c.mrt').read().splitlines()[98:]:
    p=line.split()
    if len(p)>=18: tabM[p[0]]=dict(L=float(p[7]),MHI=float(p[13]))
fg={n:1.33*tabM[n]['MHI']/(1.33*tabM[n]['MHI']+0.5*tabM[n]['L']) for n,_ in gals}
laws={'PL':law('gd'),'X':(xlaw.YY,xlaw.GG)}
A=np.arange(0.70,1.61,0.05)
def pergal(yy,g,a0):
    out={}
    for name,d in gals:
        r,v,ev,vg,vd,vb=d[:,0],d[:,1],d[:,2],d[:,3],d[:,4],d[:,5]; best=np.inf
        for Y in Ygrid:
            vb2=np.sign(vg)*vg**2+Y*vd**2+1.4*Y*vb**2; gb=np.maximum(vb2,1e-6)/r
            vm=np.sqrt(a0*np.interp(gb/a0,yy,g)*r)
            c=np.sum(((vm-v)/np.sqrt(ev**2+(0.03*v)**2))**2)+(np.log10(Y/0.5)/0.1)**2
            best=min(best,c)
        out[name]=best
    return out
for k,(yy,g) in laws.items():
    C=[pergal(yy,g,a*a0p/0.862) for a in A]
    for lab,sub in (('all',[n for n,_ in gals]),('stars (f<0.5)',[n for n,_ in gals if fg[n]<0.5]),('gas f>0.7',[n for n,_ in gals if fg[n]>0.7])):
        t=np.array([sum(c[n] for n in sub) for c in C]); i=t.argmin(); j=slice(max(i-2,0),i+3); p=np.polyfit(A[j],t[j],2)
        best=-p[1]/2/p[0]; npts=sum(len(d) for n,d in gals if n in sub); sc=max(t.min()/(npts-len(sub)),1); err=np.sqrt(sc/p[0])
        print(f"{k:2s} {lab:14s} a0={best:.2f}+-{err:.2f}  chi2min={t.min():.0f} dchi2(0.862)={(np.interp(0.862,A,t)-t.min())/sc:.1f}",flush=True)
