"""Frozen Milky Way predictions for Gaia DR4 (written 2026-11-27, before the 2 Dec release).
TC + V1 entry rule at a0 = cH/2pi = 0.862 (Planck), wall age t = tL(0.039) = 0.55 Gyr.
Baryons: stars+cold gas Md (exp. disc, Rd 2.6), hot halo 3.8e9 inside 50 kpc (beta=0.5)."""
import numpy as np, traffic2 as T, mwshape as W, glens as GL
G=T.G
def setlaw(a0):
    Z=lambda D:1+D+D**6/729; Dg=np.logspace(-6,4,100001); X=Dg-Dg/Z(Dg); aD=a0*1e-10/(1e6/3.0857e19)
    T.law=lambda gN: aD*np.interp(gN/aD,X,Dg)
R=np.array([30,50,70,100,150,200,273])
def table(M,r): return np.interp(R,r,M)/1e11
def vc(M,r,x): return np.sqrt(G*np.interp(x,r,M)/x)
def turnover(M,r):
    x=np.logspace(np.log10(20),np.log10(300),300); v=vc(M,r,x); s=np.gradient(np.log(v),np.log(x))
    k=np.where(s<-0.15)[0]; return x[k[0]] if len(k) else np.nan
if __name__=='__main__':
    setlaw(0.862); t=GL.tL(0.039); out={}
    print('wall age %.2f Gyr; data chi2 uses the 10 halo-star points in mwshape (no satellites)'%t)
    print('%-34s %5s %5s | M(<r)/1e11 at %s | M100/M50 | vc 50/100/200 | turnover'%('model','wall','chi2',' '.join('%d'%x for x in R)))
    for Md in [7.0e10,8.0e10]:
        S=W.build(Md,1e12,10,ac=False); M=S['Mtc']; r=S['r']
        print('%-34s %5s %5.1f | %s | %.2f | %s | -'%('TC alone, Md=%.1e'%Md,'-',W.chi(M,r),' '.join('%5.2f'%x for x in table(M,r)),np.interp(100,r,M)/np.interp(50,r,M),' '.join('%3.0f'%vc(M,r,x) for x in (50,100,200))))
        for Mh in [0.8e12,1.0e12,1.2e12,1.5e12]:
            S=W.build(Md,Mh,W.cD(Mh)); M,rw=W.v1mass(S,t=t); r=S['r']; out[(Md,Mh)]=(M,r,rw)
            print('%-34s %5.0f %5.1f | %s | %.2f | %s | %.0f'%('V1 Md=%.1e M200=%.1e'%(Md,Mh),rw,W.chi(M,r),' '.join('%5.2f'%x for x in table(M,r)),np.interp(100,r,M)/np.interp(50,r,M),' '.join('%3.0f'%vc(M,r,x) for x in (50,100,200)),turnover(M,r)))
    for Mh,c in [(1.0e12,10),(1.2e12,12),(0.9e12,15)]:
        S=W.build(7.0e10,Mh,c,ac=False); M=S['Mb']+S['Mdm']; r=S['r']
        print('%-34s %5s %5.1f | %s | %.2f | %s | -'%('LCDM M200=%.1e c=%d'%(Mh,c),'-',W.chi(M,r),' '.join('%5.2f'%x for x in table(M,r)),np.interp(100,r,M)/np.interp(50,r,M),' '.join('%3.0f'%vc(M,r,x) for x in (50,100,200))))
    np.save('mwdr4.npy',np.array([out],dtype=object),allow_pickle=True)
