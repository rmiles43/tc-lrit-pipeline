import numpy as np, cluster2 as C2
def walls(sh): S=set(sh); return len(set(g for f in sh for g in C2.nb(f))-S)
d=np.load("clw_16.2107_17.613.npy")
# keep lowest dG per n
best={}
for n,P,Wl,g in d:
    if n not in best or g<best[n][1]: best[n]=(Wl,g)
n=np.array(sorted(best)); Wl=np.array([best[k][0] for k in n]); G=np.array([best[k][1] for k in n])
A=np.vstack([Wl,-n,np.ones_like(n)]).T; (a,b,c),*_=np.linalg.lstsq(A,G,rcond=None)
print(f"fit dG = {a:.3f}*walls - {b:.3f}*n + {c:.3f};  max|res| = {abs(G-A@[a,b,c]).max():.2f} nats")
def wmin_list(N,keep=80):
    cur={C2.canon([(0,0,0)])}; out=[3]
    for k in range(2,N+1):
        nxt=set()
        for cl in cur:
            S=set(cl)
            for f in cl:
                for g in C2.nb(f):
                    if g not in S: nxt.add(C2.canon(list(S|{g})))
        wm=min(walls(x) for x in nxt); cur=set([x for x in nxt if walls(x)==wm][:keep]); out.append(wm)
    return np.array(out)
Wm=wmin_list(120)
nn=np.arange(1,len(Wm)+1)
def barrier(a):
    g=a*Wm-b*nn+c; k=np.argmax(g[:110]); return g[k],nn[k],Wm[k]
B,ns,ws=barrier(a)
print(f"exact-calibrated barrier at D_c: B = {B:.1f} nats at n* = {ns} faces ({ws} wall faces); CNT estimate 88.4")
delta=17.613-a
for eps in (17.0,17.38,17.61):
    print(f"  eps_p = {eps}: B = {barrier(eps-delta)[0]:.1f}")
# check eps dependence directly: dG(single face) should shift by 3 per unit eps
np.save("fit_walls.npy",np.array([a,b,c]))
