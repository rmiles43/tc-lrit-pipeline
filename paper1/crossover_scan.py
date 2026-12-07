"""Paper I, Section 6 and Figure 4: n_c/n_b and sigma/m against the transfer decoupling temperature T_D through the
crossover, with the lattice systematics (rebuilt 2026-12-06).

Columns of crossover_scan.txt: T_D (GeV), Lambda_T (TeV), n_c/n_b, sigma/m at 1460 km/s, m_c (GeV), band low, band high
(band = the lattice variants of crossover.LATTICE_VARIANTS: T_c, crossover width, v^2 scale, T*).
Also: the plateau (T_D >= 160 GeV) and its spread, and the T_D at which sigma/m crosses given values.
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from scipy.optimize import brentq
import crossover as C, params as P

GRID=[15,20,25,30,40,50,60,80,100,120,128,131.7,135,140,145,150,155,160,200,250,300]
if __name__=='__main__':
    rows=[]
    print(" T_D   Lambda_T  n_c/n_b  m_c    sigma/m  band")
    for TD in GRID:
        r,mc=C.selfcons(TD); s=C.sm(mc); b=[C.sm(C.selfcons(TD,**kw)[1]) for kw in C.LATTICE_VARIANTS]
        rows.append((TD,C.LamT(TD)/1e3,r,s,mc,min(b),max(b)))
        print(f" {TD:6.1f}  {C.LamT(TD)/1e3:6.1f}   {r:.4f}  {mc:5.3f}  {s:.4f}  {min(b):.4f}-{max(b):.4f} ({(max(b)-min(b))/2/s*100:.1f}%)")
    np.savetxt(os.path.join(HERE,'crossover_scan.txt'),np.array(rows),header='T_D LambdaT_TeV n_c/n_b sigma_m m_c band_lo band_hi')
    pl=[r for r in rows if r[0]>=160]
    s_pl=np.array([r[3] for r in pl]); r_pl=np.array([r[2] for r in pl])
    print(f"plateau, T_D = 160-300 GeV: n_c/n_b {r_pl.min():.3f}-{r_pl.max():.3f}, sigma/m {s_pl.min():.4f}-{s_pl.max():.4f}; "
          f"at T_D = 200 GeV {C.sm(C.selfcons(200)[1]):.4f}")
    lat=[r for r in rows if r[0]==200][0]; print(f"lattice spread on the plateau (200 GeV): +/- {(lat[6]-lat[5])/2:.4f}")
    f=lambda T,x: C.sm(C.selfcons(T)[1])-x
    for x in (0.055,0.056,0.072):
        T=brentq(f,100,300,args=(x,),xtol=0.05); print(f"sigma/m = {x} at T_D = {T:.1f} GeV (Lambda_T = {C.LamT(T)/1e3:.1f} TeV)")
