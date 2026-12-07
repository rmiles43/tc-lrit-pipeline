import numpy as np
exec(open('fopen2.py').read().split('for W in')[0])
from scipy.optimize import brentq
W=6; mu=2/np.e
Ds=np.concatenate([np.linspace(0.02,1,50),np.linspace(1.02,4.5,176)])
fo_=np.array([2*fo(W,D/3,1.0) for D in Ds])
np.save('lat_fopen.npy',np.vstack([Ds,fo_]))
Dm=brentq(lambda D: fo(W,D/3,1.0)-3*np.log(D/3),2,8); print("D_m",Dm)
d1=np.gradient(fo_,Ds); d2=np.gradient(d1,Ds)
h1=d1-mu; h2=d2
# healthy: h' < 0 and h'' < 0  (P=-M4 h)
for D,a,b,c in zip(Ds[::8],fo_[::8],h1[::8],h2[::8]): print(f"D={D:.3f} f_open={a:.4f} f'-mu={b:+.4f} f''={c:+.4f}")
ghost=h1>0; grad=(h1<0)&(h2>0)
def edges(mask):
    out=[];prev=None
    for D,m in zip(Ds,mask):
        if m!=prev: out.append((round(D,3),bool(m))); prev=m
    return out
print("ghost (f'>mu):",edges(ghost)); print("gradient-unstable:",edges(grad))
print("lnZ_open/D max:",(fo_/Ds).max(),"at",Ds[(fo_/Ds).argmax()])
