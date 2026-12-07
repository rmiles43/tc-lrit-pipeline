import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, pickle, sys
sys.path.insert(0,WORK+'/a0')
from scipy.optimize import brentq
exec(open(WORK+'/a0/fopen2.py').read().split('for W in')[0])
Dc=6*np.e; W=6; A=np.sqrt(3)/2; sw=1.20
dg_v=2*(3*np.log(Dc/3)-fo(W,Dc/3,1.0))          # closed - open per vertex (nats), lattice, P3 per edge
print(f"|dg| per vertex at D_c = {dg_v:.3f}")
lnR=np.log(1.658e26/1.682e-15)                   # ln(R_Lambda/d_p): vertex clock c/d_p, one conversion per vertex per Hubble time
def cnt(eps):
    sig=eps-sw; gA=dg_v/A; B=np.pi*sig**2/gA; r=sig/gA; nstar=np.pi*r**2/A
    Zel=np.sqrt(B/(4*np.pi))/nstar; rim=2*np.pi*r
    return B,np.log(Zel),np.log(rim)
f=lambda e: cnt(e)[0]-(lnR+cnt(e)[1]+cnt(e)[2])
e_cnt=brentq(f,12,22); B,lz,lr=cnt(e_cnt)
print(f"CNT horizon rule: eps1 = {e_cnt:.3f}  (paper 16.21);  B={B:.1f}  ln Zel={lz:+.2f} ln rim={lr:+.2f}  dε/dlnΓ={ (e_cnt-sw)/(2*B):.3f}")
# ---- exact discrete cluster ladder (polyiamonds, counted by wall faces) ----
sc=pickle.load(open(WORK+'/a0/shapecount_34_1.pkl','rb'))
dgf=dg_v/2.0                                      # per face: two triangles per vertex
def G_of_n(eps):
    sig=eps-sw; ns=np.array(sorted(sc)); G=[]
    for n in ns:
        Z=sum(g*np.exp(-sig*w) for w,g in sc[n].items())
        G.append(-np.log(Z)-dgf*n)
    return ns,np.array(G)
def G_ext(eps,nmax=400):
    # extend beyond n=34 with the compact-shape law W_min(n) fitted on the counted range, entropy per size from last points
    ns,G=G_of_n(eps)
    Wm=np.array([min(sc[n]) for n in ns]); sig=eps-sw
    S=-(G+dgf*ns)-(-sig*Wm)                       # log shape multiplicity at minimum (incl. near-min)
    p=np.polyfit(np.sqrt(ns[10:]),Wm[10:],1); ps=np.polyfit(ns[10:],S[10:],1)
    n2=np.arange(1,nmax+1); W2=np.where(n2<=ns[-1],np.interp(n2,ns,Wm),np.polyval(p,np.sqrt(n2)))
    S2=np.where(n2<=ns[-1],np.interp(n2,ns,S),np.polyval(ps,n2))
    return n2, sig*W2-S2-dgf*n2, W2
def bd(eps):
    n,G,Wn=G_ext(eps); k=np.argmax(G); B=G[k]
    att=np.maximum(Wn,1.0)                         # attachment sites ~ wall faces adjacent to the cluster
    J=1.0/np.sum(np.exp(G[:k+60])/att[:k+60])      # Becker-Doring steady flux per attempt (from monomers)
    return B,n[k],np.log(J)+B                      # ln(prefactor) = ln J + B
for e in (16.21,16.31):
    B,ns,lp=bd(e); Bc,lz,lr=cnt(e)
    print(f"eps={e}: exact-ladder barrier {B:.1f} at n*={ns} faces (CNT {Bc:.1f});  ln prefactor: BD {lp:+.2f}  vs CNT {lz+lr:+.2f}")
g=lambda e: -np.log(1/np.sum(np.exp(G_ext(e)[1][:np.argmax(G_ext(e)[1])+60])/np.maximum(G_ext(e)[2][:np.argmax(G_ext(e)[1])+60],1)))-lnR
e_bd=brentq(g,14,20)
print(f"horizon rule with exact cluster ladder (Becker-Doring): eps1 required = {e_bd:.3f}   vs rule's 16.31  -> offset {16.31-e_bd:+.3f} nat")
