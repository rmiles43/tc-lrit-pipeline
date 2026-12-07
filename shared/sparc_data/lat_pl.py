import numpy as np, warnings; warnings.filterwarnings('ignore')
import marg as M
a0=M.a0; conv=1e6/3.086e19
Z=lambda D:1+D+D**6/729
Dst,Dm,s1,s2=(729/5)**(1/6),3.4614,0.65665,1.706
Dg=np.logspace(-9,6,80001)
def s_lat(D):
    s=D/Z(D)
    s=np.where(D>Dst, np.where(D<Dm, s1+(s2-s1)*(D-Dst)/(Dm-Dst), s2), s)
    return s
Xg=Dg-s_lat(Dg)              # g_N/a0 as function of D=g/a0 ; monotone (slope>=0.1)
assert np.all(np.diff(Xg)>0)
def g_lat(gb): return a0*np.exp(np.interp(np.log(np.maximum(gb,1e-30)/a0),np.log(Xg),np.log(Dg)))
M.g_pl=g_lat   # reuse 'PL' slot in model()
o=np.load('marg.npy',allow_pickle=True)
names=list(o[:,0]); out=[]
for i,n in enumerate(names):
    (c,x),N=M.fit(n,'PL'); out.append((n,c,N,x))
c_lat=np.array([r[1] for r in out]); N=np.array([r[2] for r in out],float)
c_tc=o[:,1].astype(float); c_pl=o[:,3].astype(float)
print("chi2: TC %.0f | plateau 0.657 a_D %.0f | lattice-level plateau 1.71 a_D %.0f"%(c_tc.sum(),c_pl.sum(),c_lat.sum()))
print("BIC:  TC %.0f | plateau %.0f | lattice plateau %.0f"%(c_tc.sum()+3*np.log(N).sum(),c_pl.sum()+3*np.log(N).sum(),c_lat.sum()+3*np.log(N).sum()))
d=c_lat-c_tc; print("lattice-plateau minus TC: better %d worse %d; largest penalties"%(np.sum(d<-0.5),np.sum(d>0.5)),[(names[i],round(d[i])) for i in np.argsort(d)[::-1][:8]])
# residuals by bin
P=[]
for (n,c,Nn,x) in out:
    d_=M.load(n); _,(vp,v,ev,gb,r)=M.model(x,n,d_,'PL')
    for k in range(len(r)): P.append((gb[k]*conv,np.log10(v[k]**2/vp[k]**2)))
P=np.array(P)
for lo,hi in [(-12.5,-11),(-11,-10),(-10,-9.5),(-9.5,-9),(-9,-8)]:
    m=(np.log10(P[:,0])>=lo)&(np.log10(P[:,0])<hi); print(" bin [%.1f,%.1f): N=%d median residual %+.3f"%(lo,hi,m.sum(),np.median(P[m,1])))
print("median fitted Y_disk:",np.median([10**r[3][0] for r in out]))
np.save('lat_pl.npy',np.array(out,dtype=object),allow_pickle=True)
