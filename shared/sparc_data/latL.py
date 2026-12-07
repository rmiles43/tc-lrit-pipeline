import numpy as np,sys
exec(open('latfit.py').read().split("if __name__")[0])
def lawL(L):
    yy,g=law('cap',0)   # lattice open then capped at coexistence
    g=np.minimum(g,yy+L); return yy,g
if __name__=='__main__':
    for L in [float(a) for a in sys.argv[1:]]:
        yy,g=lawL(L); tot,Ym,rb=fitall(yy,g)
        print(f"lattice + deficit cap L={L}: chi2+prior={tot:8.0f} median Y={Ym:.2f} resid "+" ".join("%+.3f"%x for x in rb),flush=True)
