import numpy as np, marg as M
R=np.load('fieldfit_rmin.npy',allow_pickle=True); A=np.array(sorted(set(R[:,1].astype(float))))
C={(r[0],float(r[1]),r[2]):float(r[3]) for r in R}; N={r[0]:int(r[4]) for r in R}
names=sorted(N); fg={n:1.33*M.tab[n]['MHI']/(1.33*M.tab[n]['MHI']+0.5*M.tab[n]['L']) for n in names}
fD={l.split()[0]:l.split()[4] for l in open('6c048959-SPARC_Lelli2016c.mrt') if len(l.split())==19 and l.split()[1].isdigit()}
def prof(sub,k):
    tot=np.array([sum(C[(n,a,k)] for n in sub) for a in A]); npts=sum(N[n] for n in sub); sc=max(tot.min()/(npts-3*len(sub)),1)
    i=tot.argmin(); j=slice(max(i-2,0),i+3); p=np.polyfit(A[j],tot[j],2); ab=-p[1]/2/p[0]; e=np.sqrt(sc/p[0])
    cm=np.array([[C[(n,a,k)] for a in A] for n in sub]); rng=np.random.default_rng(2); bs=[]
    for _ in range(400):
        t=cm[rng.integers(0,len(sub),len(sub))].sum(0); ii=t.argmin(); jj=slice(max(ii-2,0),ii+3); pp=np.polyfit(A[jj],t[jj],2); bs.append(-pp[1]/2/pp[0] if pp[0]>0 else A[ii])
    return ab,e,np.percentile(bs,[16,84]),tot.min(),npts,(np.interp(0.862,A,tot)-tot.min())/sc
for lab,sub in [('all 153',names),('gas-dominated f>0.5',[n for n in names if fg[n]>0.5]),('f>0.5 TRGB/Cepheid',[n for n in names if fg[n]>0.5 and fD[n] in '23']),('stars dominate',[n for n in names if fg[n]<=0.5])]:
    print('%s  N=%d'%(lab,len(sub)))
    for k in ('alg','round','qum'):
        ab,e,bs,cmin,npts,d862=prof(sub,k)
        print('   %-6s a0=%.2f +- %.2f (boot %.2f-%.2f)  chi2min=%.0f / %d pts   dchi2(0.862)=%.1f'%(k,ab,e,*bs,cmin,npts,d862))
