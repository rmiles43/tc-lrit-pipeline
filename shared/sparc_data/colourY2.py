import numpy as np, marg as M
Y,fg,Cf,Cp,Np,Ag=np.load('colourY.npy',allow_pickle=True)
G=4.30091e-6; kms2kpc_to_SI=1e6/3.0857e19   # (km/s)^2/kpc -> m/s^2
Rd={}
for l in open('6c048959-SPARC_Lelli2016c.mrt'):
    p=l.split()
    if len(p)>15 and p[0] in Y: Rd[p[0]]=float(p[11])
out={}
for n in Y:
    d=M.load(n); r=d[:,0]; v=d[:,1]; ev=d[:,2]
    vg2=np.sign(d[:,3])*d[:,3]**2; vs2=Y[n]*(d[:,4]**2+d[:,5]**2); vb2=np.maximum(vg2+vs2,0)
    viol=np.max(np.sqrt(vb2)/v)            # >1 means Newtonian baryons exceed observed: no a0 can fix
    Mb=M.tab[n]['MHI']*1.33+Y[n]*M.tab[n]['L']; Vf=M.tab[n]['Vf']
    a_btf=(Vf**4/(G*Mb))*kms2kpc_to_SI*1e10 if Vf>0 else np.nan
    o=r>=3*Rd[n]
    if o.sum()>=3:
        c=[]
        for a in Ag:
            M.a0=a*1e-10*3.086e19/1e6; gb=np.maximum(vg2+vs2,1e-6)/r
            c.append(np.sum((((np.sqrt(M.g_pl(gb)*r)-v)/ev)[o])**2))
        c=np.array(c)
    else: c=None
    out[n]=dict(viol=viol,abtf=a_btf,c=c,no=o.sum())
def summ(sub,lab):
    v=np.array([out[n]['viol'] for n in sub]); ab=np.array([out[n]['abtf'] for n in sub]); ab=ab[np.isfinite(ab)]
    cs=[n for n in sub if out[n]['c'] is not None]; tot=sum(out[n]['c'] for n in cs)
    rng=np.random.default_rng(3); bs=[Ag[sum(out[cs[k]]['c'] for k in rng.integers(0,len(cs),len(cs))).argmin()] for _ in range(1000)]
    bb=[np.median(ab[rng.integers(0,len(ab),len(ab))]) for _ in range(1000)]
    print('%-28s N=%3d  max-disc violations(>1.05): %2d | BTFR a0 median %.2f (boot %.2f-%.2f, N=%d) | outer fit (r>=3Rd) a0 %.2f (boot %.2f-%.2f, N=%d, chi2/pt %.2f)'%(
        lab,len(sub),(v>1.05).sum(),np.median(ab),*np.percentile(bb,[16,84]),len(ab),Ag[tot.argmin()],*np.percentile(bs,[16,84]),len(cs),tot.min()/sum(out[n]['no'] for n in cs)))
N=list(Y)
for lab,sub in [('all',N),('star-dominated f<0.5',[n for n in N if fg[n]<0.5]),('star-dom, no max-disc viol.',[n for n in N if fg[n]<0.5 and out[n]['viol']<=1.05]),
                ('gas-dominated f>0.5',[n for n in N if fg[n]>0.5]),('Y>=0.9',[n for n in N if Y[n]>=0.9]),('Y<0.9 star-dom',[n for n in N if Y[n]<0.9 and fg[n]<0.5])]:
    summ(sub,lab)
