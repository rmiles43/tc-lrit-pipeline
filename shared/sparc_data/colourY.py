import numpy as np, os, marg as M
W={}
for l in open('wise_ii.table1'):
    p=l.split()
    if len(p)==6 and p[0][0].isalpha() and p[0]!='Galaxy':
        try: W[p[0]]=dict(logL=float(p[1]),logM=float(p[2]),col=float(p[4]),ML=float(p[5]))
        except: pass
names=[n for n in W if n in M.tab and M.tab[n]['Q']<3 and M.tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
Y={n:10**W[n]['logM']/M.tab[n]['L'] for n in names}
fg={n:1.33*M.tab[n]['MHI']/(1.33*M.tab[n]['MHI']+10**W[n]['logM']) for n in names}
D={n:M.load(n) for n in names}
Ag=np.arange(0.40,1.81,0.02); sg=np.arange(-0.3,0.301,0.025)
def chi(n,a,Yd,bulge=1.0):
    M.a0=a*1e-10*3.086e19/1e6; d=D[n]; r=d[:,0]; v=d[:,1]; ev=d[:,2]
    vg2=np.sign(d[:,3])*d[:,3]**2; vs2=Yd*d[:,4]**2+bulge*Yd*d[:,5]**2
    gb=np.maximum(vg2+vs2,1e-6)/r; return np.sum(((np.sqrt(M.g_pl(gb)*r)-v)/ev)**2), len(r)
# per-galaxy chi2 curves: fixed colour Y, and Y marginalised (profiled) with 0.1 dex prior
Cf={};Cp={};Np={}
for n in names:
    Cf[n]=np.array([chi(n,a,Y[n])[0] for a in Ag]); Np[n]=len(D[n])
    Cp[n]=np.array([min(chi(n,a,Y[n]*10**s)[0]+(s/0.1)**2 for s in sg) for a in Ag])
np.save('colourY.npy',np.array([Y,fg,Cf,Cp,Np,Ag],dtype=object),allow_pickle=True)
def est(sub,C):
    t=np.array([C[n] for n in sub]); tot=t.sum(0); i=tot.argmin()
    rng=np.random.default_rng(1); bs=[Ag[t[rng.integers(0,len(sub),len(sub))].sum(0).argmin()] for _ in range(1000)]
    npts=sum(Np[n] for n in sub); return Ag[i],np.percentile(bs,[16,84]),tot.min()/npts
yv=np.array(list(Y.values()))
print('N=%d galaxies; colour Upsilon_[3.6]: median %.2f, 16-84 %.2f-%.2f'%(len(names),np.median(yv),*np.percentile(yv,[16,84])))
for lab,sub in [('all',names),('star-dominated f_gas<0.5',[n for n in names if fg[n]<0.5]),('f_gas<0.3',[n for n in names if fg[n]<0.3]),
                ('gas-dominated f_gas>0.5',[n for n in names if fg[n]>0.5])]:
    ys=np.median([Y[n] for n in sub])
    for tag,C in [('fixed colour Y',Cf),('Y prior 0.1 dex',Cp)]:
        a,b,cn=est(sub,C); print('%-26s N=%3d medY %.2f | %-16s a0=%.2f (boot %.2f-%.2f) chi2/pt %.2f'%(lab,len(sub),ys,tag,a,*b,cn))
