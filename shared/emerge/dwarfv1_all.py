from dwarfv1 import *
from multiprocessing import Pool
def host_rho(h,d):
    Mb,Mh=HOST[h]; c=10**(0.905-0.101*np.log10(Mh*0.674/1e12)); R200=(3*Mh/(4*np.pi*200*T.rho_c))**(1/3); rs=R200/c
    m=lambda x: np.log(1+x)-x/(1+x); x=d/rs; return T.fc*Mh/m(c)/(4*np.pi*rs**3)/(x*(1+x)**2)
def one(args):
    row,U,mfac,cfac=args; n,h,d,L,Re,s,em,ep=row
    S=subhalo(U*L,Re,h,d,Mh=1e9*(U*L/1e5)**0.5*mfac,cfac=cfac); r=S['r']
    M,rw,surv=v1profile(S,N=20000)
    sT=sigma(r,S['Mtc'],Re); sV=sigma(r,M,Re); sL=sigma(r,S['Mb']+S['Mdm'],Re)
    Mhost=S['Mtc']+host_rho(h,d)*4/3*np.pi*r**3; sH=sigma(r,Mhost,Re)
    return (n,h,d,L,Re,s,em,ep,sT,sV,sL,sH,rw,S['rt'],np.interp(2*Re,r,surv))
if __name__=='__main__':
    for U,mfac,cfac in [(2,1,1),(2,0.3,1),(2,1,2)]:
        with Pool() as p: out=p.map(one,[(x,U,mfac,cfac) for x in rows])
        a=np.array([o[5:] for o in out],float)
        def med(k): return np.median(a[:,k]/a[:,0])
        def chi(k): return sum(J.pull(o[k],o[5],o[6],o[7])**2 for o in out)
        print('U=%d Mh x%.1f c x%.0f: med pred/obs  TC %.2f | V1 %.2f | LCDM subhalo %.2f | TC+host droplets %.2f   chi2 TC %.0f V1 %.0f LCDM %.0f | wall<rt in %d; survivors(<2Re)>0 in %d'%(
            U,mfac,cfac,med(3),med(4),med(5),med(6),chi(8),chi(9),chi(10),sum(o[12]<o[13] for o in out),sum(o[14]>0 for o in out)))
    np.save('dwarfv1.npy',np.array(out,dtype=object),allow_pickle=True)
    ws=np.array([o[12]/o[13] for o in out]); print('wall/tidal radius: min %.2f median %.2f'%(ws.min(),np.median(ws)))
