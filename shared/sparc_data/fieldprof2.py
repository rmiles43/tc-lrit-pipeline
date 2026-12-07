import numpy as np, marg as M
R=np.load('fieldfit2.npy',allow_pickle=True); A=np.array(sorted(set(R[:,1].astype(float))))
C={(r[0],float(r[1]),r[2],int(r[3])):float(r[4]) for r in R}; N={(r[0],int(r[3])):int(r[5]) for r in R}
names=sorted(set(R[:,0])); fg={n:1.33*M.tab[n]['MHI']/(1.33*M.tab[n]['MHI']+0.5*M.tab[n]['L']) for n in names}
fD={l.split()[0]:l.split()[4] for l in open('6c048959-SPARC_Lelli2016c.mrt') if len(l.split())==19 and l.split()[1].isdigit()}
def prof(sub,k,c):
    tot=np.array([sum(C[(n,a,k,c)] for n in sub) for a in A]); npts=sum(N[(n,c)] for n in sub); sc=max(tot.min()/(npts-3*len(sub)),1)
    i=tot.argmin()
    if i in (0,len(A)-1): return None,None,None,tot,npts,sc
    j=slice(max(i-2,0),i+3); p=np.polyfit(A[j],tot[j],2); ab=-p[1]/2/p[0]; e=np.sqrt(sc/p[0])
    cm=np.array([[C[(n,a,k,c)] for a in A] for n in sub]); rng=np.random.default_rng(2); bs=[]
    for _ in range(400):
        t=cm[rng.integers(0,len(sub),len(sub))].sum(0); ii=t.argmin(); jj=slice(max(ii-2,0),ii+3); pp=np.polyfit(A[jj],t[jj],2); bs.append(-pp[1]/2/pp[0] if pp[0]>0 else A[ii])
    return ab,e,np.percentile(bs,[16,84]),tot,npts,sc
subs=[('all 153',names),('gas f>0.5',[n for n in names if fg[n]>0.5]),('gas f>0.5 TRGB/Ceph',[n for n in names if fg[n]>0.5 and fD[n] in '23']),('stars dominate',[n for n in names if fg[n]<=0.5])]
for c in (1,0):
  print('==== points', 'r>=R_d' if c else 'all')
  for lab,sub in subs:
    print(' %s N=%d'%(lab,len(sub)))
    for k in ('alg','round','qum'):
        ab,e,bs,tot,npts,sc=prof(sub,k,c); d862=(np.interp(0.862,A,tot)-tot.min())/sc
        frac=np.mean([min(C[(n,a,k,c)] for a in A)<min(C[(n,a,'alg',c)] for a in A) for n in sub]) if k!='alg' else np.nan
        s='a0=%.2f+-%.2f (boot %.2f-%.2f)'%(ab,e,*bs) if ab else 'edge (min at %.2f)'%A[tot.argmin()]
        print('   %-5s %-36s chi2min=%6.0f/%d  dchi2(0.862)=%5.1f  frac better than alg=%.2f'%(k,s,tot.min(),npts,d862,frac))
