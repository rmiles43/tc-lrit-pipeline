"""Paper III, Section 4: shape entropy of the switch nucleus and the shifted z_T.
S is the exact peak envelope of ln g(n) at 200 triangles, from the exact minimum-wall shape counts
(a0/shapecount_exact.py, n <= 240).  The peaks are the first size of each wall level, where g(n) is
largest; S(200) is the linear interpolation between the peaks at n = 193 and 204.  The earlier
extrapolation from n <= 34 and the size-resolved values over 190-230 are printed for comparison."""
import numpy as np, pickle, os, math
from scipy.optimize import brentq
def _repo(p=os.path.dirname(os.path.abspath(__file__))):
    while p != os.path.dirname(p) and not os.path.exists(os.path.join(p,'MANIFEST.md')): p=os.path.dirname(p)
    return p
W=os.environ.get('TCLRIT_WORK') or os.path.join(_repo(),'.work')   # see setup_paths.sh
os.chdir(os.path.join(W,'sparc_data'))
src=open('hyb.py').read(); exec(src[:src.index("if __name__=='__main__'")])
yy,gg=lawH('D',L=0.8); Om,OL=0.315,0.685
E=lambda z: np.sqrt(Om*(1+z)**3+OL); OLz=lambda z: OL/E(z)**2
DH=lambda z: np.interp(np.pi*(1-OLz(z))/np.sqrt(OLz(z)),yy,gg)
D,go=np.load(os.path.join(W,'a0','lat_fopen.npy')); dg=lambda d: np.interp(d,D,go)-6*np.log(d/3)
D0=DH(0.036); h=1e-3; dBdD=-(np.log(dg(D0+h))-np.log(dg(D0-h)))/(2*h)*244
zT=lambda S: brentq(lambda zz: DH(zz)-(D0+S/dBdD),0,0.5)
def sigma(p): return 2*math.floor(p*p/12-p/2)+p
def wmin(n):
    p=3
    while sigma(p)<n: p+=1
    return p
g=pickle.load(open(os.path.join(W,'a0','shapecount_exact_240.pkl'),'rb'))
pk=[n for n in sorted(g) if n>=8 and wmin(n)>wmin(n-1)]; pn=np.array(pk); pl=np.array([np.log(g[n]) for n in pk])
S=float(np.interp(200.,pn,pl)); z=zT(S)
print(f"exact peaks: n=193 g={g[193]} (ln {np.log(g[193]):.2f}), n=204 g={g[204]} (ln {np.log(g[204]):.2f})")
print(f"S(peak envelope) at 200 triangles = {S:.2f} nats -> z_T = {z:.3f}; eps2 window shift +{S/32.3:.2f} nat")
win=range(190,231); Sw=[np.log(g[n]) for n in win]
print(f"size-resolved, n = 190-230: S = {min(Sw):.1f} to {max(Sw):.1f} nats -> z_T = {zT(min(Sw)):.3f} to {zT(max(Sw)):.3f}; mean S {np.mean(Sw):.1f} -> {zT(np.mean(Sw)):.3f}")
sel=pn<=34
for lab,f in (('ln n',np.log),('n^1/4',lambda x:x**0.25),('sqrt n',np.sqrt)):
    So=np.polyval(np.polyfit(f(pn[sel]),pl[sel],1),f(200.))
    print(f"  earlier extrapolation from n<=34 ({lab}): S = {So:.1f} nats -> z_T = {zT(So):.3f}")
