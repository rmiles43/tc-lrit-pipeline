import numpy as np, os, sys
sys.path.insert(0,os.getcwd())
import crossover as C, discrete_models as DM
rng=np.random.default_rng(18)
T,L,s=np.loadtxt('prior_lambda_grid.txt',unpack=True); lnL=np.log(L)
m2=np.array([DM.m2lnL(x) for x in s]); w=np.exp(-(m2-m2.min())/2)
cdf=np.concatenate([[0],np.cumsum(0.5*(w[1:]+w[:-1])*np.diff(lnL))]); cdf/=cdf[-1]; pri=(lnL-lnL[0])/(lnL[-1]-lnL[0])
x160=np.log(C.LamT(160)/1e3)
print(f"T_f = {C.P.TF:.0f} GeV: P(T_D >= 160) = {1-np.interp(x160,lnL,cdf):.2f} posterior, {1-np.interp(x160,lnL,pri):.2f} prior; "
      f"P(T_D >= T*) = {1-np.interp(np.log(C.LamT(131.7)/1e3),lnL,cdf):.2f}")
q=[np.exp(np.interp(p,cdf,lnL)) for p in (0.16,0.5,0.84)]; qT=[np.interp(p,cdf,T) for p in (0.16,0.5,0.84)]
print(f"  posterior Lambda_T median {q[1]:.0f} TeV (68% {q[0]:.0f}-{q[2]:.0f}); T_D median {qT[1]:.0f} GeV ({qT[0]:.0f}-{qT[2]:.0f})")
u=rng.uniform(lnL[0],lnL[-1],400000); wu=np.exp(-(np.interp(u,lnL,m2)-m2.min())/2)
print(f"  check, Monte Carlo: P(T_D >= 160) = {np.sum(wu[u>=x160])/np.sum(wu):.2f}")
for lab,kw in (("floor 0.003",dict(floor=0.003)),("floor 0.03",dict(floor=0.03)),("without Andrade et al.",dict(andrade='none'))):
    m2v=np.array([DM.m2lnL(x,**kw) for x in s]); wv=np.exp(-(m2v-m2v.min())/2)
    cv=np.concatenate([[0],np.cumsum(0.5*(wv[1:]+wv[:-1])*np.diff(lnL))]); cv/=cv[-1]
    print(f"  {lab}: P(T_D >= 160) = {1-np.interp(x160,lnL,cv):.2f}")
