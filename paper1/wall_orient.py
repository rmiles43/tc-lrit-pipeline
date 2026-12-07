"""Paper I: orientation check of the closed|empty wall. On the triangular lattice the three edge directions are
equivalent by symmetry, so the wall along the rows (wall_empty.py) covers all three. The inequivalent orientation is
perpendicular to the rows (armchair). Here a cylinder of W columns has k closed columns (x = e) and W-k empty columns
(x = 0) in every row: two vertical walls. Per row: ln lam_mixed = 6k ln x - 2 f_v, so f_v = wall free energy per row.
Row height = sqrt(3)/2 lattice spacings, so the cost per lattice spacing of wall is f_v / (sqrt(3)/2).
Edges on the boundary between a closed and an empty column take the fugacity of the column they are assigned to;
both assignments are run (the left/right slanted edge at the seam belongs to the closed or to the empty column)."""
import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, os
here=os.path.dirname(os.path.abspath(__file__))
src=os.path.join(here,'../paper3/a0/tm.py')
if not os.path.exists(src): src=WORK+'/a0/tm.py'
exec(open(src).read().split('if __name__')[0])
def row_sites(W,xs,seam_closed):
    """Like tm.row but with a fugacity per column. Site i owns its left slanted edge l_i, its inner edge r_i and its top
    edge t_i. At a seam (x_{i-1} != x_i) the left edge l_i takes the closed column's x if seam_closed, else the empty one's."""
    G=None
    for i in range(W):
        xi=xs[i]; xl=xi
        xp=xs[i-1]
        if xp!=xi: xl=max(xp,xi) if seam_closed else min(xp,xi)
        wi=np.array([1.0,xi,xi*xi]); wl=np.array([1.0,xl,xl*xl])
        A=np.einsum('l,r,blr,trm->btlm',wl,wi,F,F)
        A=A*wi[None,:,None,None]
        if G is None: G=A.reshape(3,3,3,3)
        else: G=np.einsum('BTam,btmn->BbTtan',G,A).reshape(G.shape[0]*3,G.shape[1]*3,3,3)
    return np.einsum('btaa->bt',G)
def lam_log(T,iters=400):
    # dominant eigenvalue of a non-negative matrix by power iteration in log space (no cancellation)
    v=np.ones(T.shape[0]); s=0.0
    for _ in range(iters):
        v=T@v; n=v.max(); v/=n; s=np.log(n)
    return s
x=np.e; h=np.sqrt(3)/2
print("check: uniform closed row, ln lam/(6W) =",[round(lam_log(row(W,x))/(6*W),6) for W in (3,4)])
for W in (4,5,6):
    for k in range(2,W-1):
        xs=[x]*k+[0.0]*(W-k)
        for seam in (True,False):
            L=lam_log(row_sites(W,xs,seam)); fv=0.5*(6*k*np.log(x)-L)
            print(f"W={W} k={k} seam edges {'closed' if seam else 'empty '}: f_v = {fv:7.3f} nats per row = {fv/h:7.3f} per lattice spacing")
print(f"horizontal wall (wall_empty.py): 17.41 nats per lattice spacing; eps_p = {eps_p:.3f}")

print("\n--- closed columns held in the closed phase (bulk faces F_closed); faces touching a seam are free ---")
def row_forced(W,xs,seam_closed):
    G=None
    for i in range(W):
        xi=xs[i]; xp=xs[i-1]; xn=xs[(i+1)%W]; xl=xi
        if xp!=xi: xl=max(xp,xi) if seam_closed else min(xp,xi)
        wi=np.array([1.0,xi,xi*xi]); wl=np.array([1.0,xl,xl*xl])
        up=F_closed if (xi>0 and xp>0) else F          # up face of site i touches l_i (seam if xp != xi)
        dn=F_closed if (xi>0 and xn>0) else F          # down face of site i touches l_{i+1}
        A=np.einsum('l,r,blr,trm->btlm',wl,wi,up,dn)*wi[None,:,None,None]
        if G is None: G=A.reshape(3,3,3,3)
        else: G=np.einsum('BTam,btmn->BbTtan',G,A).reshape(G.shape[0]*3,G.shape[1]*3,3,3)
    return np.einsum('btaa->bt',G)
for W in (4,5,6):
    for k in range(2,W-1):
        xs=[x]*k+[0.0]*(W-k)
        for seam in (True,False):
            L=lam_log(row_forced(W,xs,seam)); fv=0.5*(6*k*np.log(x)-L)
            print(f"W={W} k={k} seam {'closed' if seam else 'empty '}: f_v = {fv:7.3f} nats/row = {fv/h:7.3f} per lattice spacing")
print("same construction for the horizontal wall (check): see wall_empty.py, 17.41")
