"""Exact free energies of open bubbles in closed plate on a strip W wide, for minimal-wall core shapes:
small shapes (n <= 22, two per size) and every convex minimal-wall hexagon that fits.
Usage: python3 scan.py W D [eps2=17.69] [wmax=24]  ->  scan_W{W}_D{D}.pkl  (list of (n, walls, G))"""
import numpy as np, sys, os, time, pickle
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.path.insert(0,os.path.join(HERE,'..','a0'))
from bubble import Bub, walls
import shapecount_exact as SE
def hull_cells(T,a,b,c):
    return {(i,j,s) for j in range(T) for i in range(T) for s in (0,1) if a<=i+j+s<=T-1 and i<=T-1-b and j<=T-1-c}
if __name__=='__main__':
    W=int(sys.argv[1]); D=float(sys.argv[2]); eps=float(sys.argv[3]) if len(sys.argv)>3 else 17.69
    wmax=int(sys.argv[4]) if len(sys.argv)>4 else 24
    B=Bub(W,D/3,eps); t0=time.time(); out=[]
    small=pickle.load(open(os.path.join(HERE,'minshapes_22.pkl'),'rb'))
    for n in range(1,23):
        for sh in small[n]:
            g=B.dG(list(sh))
            if g is not None: out.append((n,walls(sh),g))
    for w in range(6,wmax+1):
        for T,a,b,c,A in SE.hulls(w):
            sh=hull_cells(T,a,b,c); g=B.dG(list(sh))
            if g is not None: out.append((A,walls(sh),g))
    pickle.dump(out,open(os.path.join(HERE,f'scan_W{W}_D{D}.pkl'),'wb'))
    print(W,D,'shapes',len(out),'max n',max(o[0] for o in out),f'{time.time()-t0:.0f}s')
