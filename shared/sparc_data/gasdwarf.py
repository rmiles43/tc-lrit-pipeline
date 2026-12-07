import numpy as np, os
import marg as M
fD={l.split()[0]:l.split()[4] for l in open('6c048959-SPARC_Lelli2016c.mrt') if len(l.split())==19 and l.split()[1].isdigit()}
names=[n for n in M.tab if M.tab[n]['Q']<3 and M.tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
fg={n:1.33*M.tab[n]['MHI']/(1.33*M.tab[n]['MHI']+0.5*M.tab[n]['L']) for n in names}
R=np.load('a0dist.npy',allow_pickle=True); A=sorted(set(R[:,1].astype(float)))
C={(r[0],float(r[1])):float(r[2]) for r in R}; N={r[0]:int(r[3]) for r in R}
def prof(sub):
    tot=np.array([sum(C[(n,a)] for n in sub) for a in A]); npts=sum(N[n] for n in sub); sc=max(tot.min()/(npts-3*len(sub)),1)
    i=tot.argmin(); j=slice(max(i-2,0),i+3); p=np.polyfit(A[j],tot[j],2); ab=-p[1]/2/p[0] if p[0]>0 else A[i]; e=np.sqrt(sc/p[0]) if p[0]>0 else np.nan
    cm=np.array([[C[(n,a)] for a in A] for n in sub]); rng=np.random.default_rng(2); bs=[]
    for _ in range(500):
        t=cm[rng.integers(0,len(sub),len(sub))].sum(0); ii=t.argmin(); jj=slice(max(ii-2,0),ii+3); pp=np.polyfit(np.array(A)[jj],t[jj],2); bs.append(-pp[1]/2/pp[0] if pp[0]>0 else A[ii])
    return ab,e,np.percentile(bs,[16,84]),(np.interp(0.862,A,tot)-tot.min())/sc,(np.interp(0.934,A,tot)-tot.min())/sc
D={n:M.load(n) for n in names}
Ag=np.arange(0.60,1.81,0.025)
def fixed(sub,Yd,gas_pts=False):
    tot=[]
    for a in Ag:
        M.a0=a*1e-10*3.086e19/1e6; c=0
        for n in sub:
            d=D[n]; r=d[:,0]; v=d[:,1]; ev=d[:,2]
            vg2=np.sign(d[:,3])*d[:,3]**2; vs2=Yd*d[:,4]**2+1.4*Yd*d[:,5]**2
            m=(vg2>vs2) if gas_pts else np.ones(len(r),bool)
            if not m.any(): continue
            gb=np.maximum(vg2+vs2,1e-6)/r; vp=np.sqrt(M.g_pl(gb)*r); c+=np.sum((((vp-v)/ev)[m])**2)
        tot.append(c)
    tot=np.array(tot); return Ag[tot.argmin()]
print('gas fraction (Upsilon=0.5): median %.2f; N(f>0.5)=%d, N(f>0.7)=%d'%(np.median(list(fg.values())),sum(f>0.5 for f in fg.values()),sum(f>0.7 for f in fg.values())))
print('\nMarginalised fits (Upsilon prior 0.5+-0.1 dex, distance and inclination within errors):')
for lab,sub in [('all 153',names),('stars dominate (f_gas<0.5)',[n for n in names if fg[n]<0.5]),('gas-dominated f_gas>0.5',[n for n in names if fg[n]>0.5]),
                ('gas-dominated f_gas>0.7',[n for n in names if fg[n]>0.7]),('f_gas>0.5 with TRGB/Cepheid',[n for n in names if fg[n]>0.5 and fD[n] in '23'])]:
    ab,e,bs,d1,d2=prof(sub)
    print('  %-30s N=%3d  a0=%.2f +- %.2f (boot %.2f-%.2f)  dchi2 at 0.862: %.1f, at 0.934: %.1f'%(lab,len(sub),ab,e,*bs,d1,d2))
print('\nFixed Upsilon, catalogue D and i: best a0 by chi2   [Yd = 0.25 / 0.5 / 0.75]')
for lab,sub in [('stars dominate (f_gas<0.5)',[n for n in names if fg[n]<0.5]),('gas-dominated f_gas>0.5',[n for n in names if fg[n]>0.5]),('gas-dominated f_gas>0.7',[n for n in names if fg[n]>0.7])]:
    print('  %-30s all points: %s | gas-dominated points only: %s'%(lab,' / '.join('%.2f'%fixed(sub,Y) for Y in (0.25,0.5,0.75)),' / '.join('%.2f'%fixed(sub,Y,True) for Y in (0.25,0.5,0.75))))
