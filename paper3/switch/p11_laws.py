"""TC-LRIT II, Section 8: look-elsewhere table for P11. The barrier (lnN.py) fixes the switch field strength D_sw for
each system; the cosmic law y_H(D) then fixes Omega_Lambda at the switch, and the cosmology fixes z_T.
Laws (y = Q(D) D = D minus the deficit; deficits as in shared/sparc_data/hyb.py, lawH):
  single triangle (P11):  y = D Q_s,  Q_s = 1 - 1/(1 + D + D^6/729)
  lattice alone:          y = D Q_lat (lattice deficit held beyond coexistence, latlaw.npy)
  crossover, no cap:      deficit = (1-w) D(1-Q_s) + w D(1-Q_lat),  w = 1 - e^-D
  adopted galactic law:   the same, deficit capped at 0.8 (TC-LRIT IV)
  D = y:                  no deficit
  plus the two other galactic weightings tried in TC-LRIT IV (w = 1 - e^-D/3; percolation), capped at 0.8.
Method A: Omega_L,sw from y_H = pi(1-O)/sqrt(O) at y = y_law(D_sw), then z_T analytically for Planck 2018.
Method B: root of D_H(z) = D_sw with D_H(z) found from the law's tabulated y(D) (monotone), at each z.
Window: 0 < z_T < 0.135 (Milky Way outer mass, Planck 2018)."""
import math, os, numpy as np
from scipy.optimize import brentq
H=os.path.dirname(os.path.abspath(__file__)); SP=os.path.join(H,'..','..','shared','sparc_data')
G={'__file__':os.path.join(H,'lnN.py')}; exec(open(os.path.join(H,'lnN.py')).read().split('print("1.')[0],G)
Bbd=G['Bbd']; age=G['age']
Dl,Ql=np.load(os.path.join(SP,'latlaw.npy'))
Qs=lambda D: 1-1/(1+D+D**6/729)
def deficit(D,kind,cap=None):
    ds=D*(1-Qs(D)); ql=np.interp(D,Dl,Ql); dl=np.where(D>Dl[-1],Dl[-1]*(1-Ql[-1]),D*(1-ql))
    if kind=='single': d=ds
    elif kind=='lattice': d=dl
    elif kind=='none': d=0*D
    else:
        if kind=='xD': w=1-np.exp(-D)
        elif kind=='xD3': w=1-np.exp(-D/3)
        elif kind=='perc':
            pp=1-np.exp(-2*D/3); pc=2*np.sin(np.pi/18); w=np.where(pp>pc,np.clip((pp-pc)/(1-pc),0,1)**(5/36),0.0)
        d=(1-w)*ds+w*dl
    return np.minimum(d,cap) if cap is not None else d
LAWS=(('Single triangle (P11, adopted)','single',None),('Lattice alone','lattice',None),
      ('Crossover w = 1 - e^-D, no cap','xD',None),('Adopted galactic law (crossover, cap 0.8)','xD',0.8),
      ('D = y (no deficit)','none',None),('Galactic variant: w = 1 - e^-D/3, cap 0.8','xD3',0.8),
      ('Galactic variant: percolation weight, cap 0.8','perc',0.8))
Om=0.315; OL=1-Om
yH=lambda O: math.pi*(1-O)/math.sqrt(O)
yinv=lambda y: brentq(lambda O: yH(O)-y,1e-4,0.99999)
OLz=lambda z: OL/(Om*(1+z)**3+OL)
zfromO=lambda O: ((OL/Om)*(1-O)/O)**(1/3)-1
Dgrid=np.linspace(0.05,8,40000)
SYS=(('Milky Way',244.0),('dwarf',242.23),('group',248.18),('cluster',251.17))
Dsw={lab:brentq(lambda D: Bbd(D)-L,1.5,2.6) for lab,L in SYS}
print("Switch field strengths from the barrier:",{k:round(v,4) for k,v in Dsw.items()})
def tlab(z): return f"{age(z)-age(0):+.2f} Gyr" if z<0 else f"{age(0)-age(z):.2f} Gyr ago"
print(f"\n{'Law':48s} {'D_H today':>9s} {'Omega_L,sw':>10s} {'z_T (A)':>8s} {'z_T (B)':>8s} {'when':>14s} {'window':>7s} {'group - MW dz':>13s}")
inwin=0; res={}
for lab,kind,cap in LAWS:
    y=Dgrid-deficit(Dgrid,kind,cap)
    mono=np.all(np.diff(y)>0)
    yof=lambda D: float(np.interp(D,Dgrid,y))
    DH=lambda z: float(np.interp(yH(OLz(z)),y,Dgrid))
    out={}
    for s,_ in SYS:
        O=yinv(yof(Dsw[s])); zA=zfromO(O)
        try: zB=brentq(lambda z: DH(z)-Dsw[s],-0.6,3)
        except ValueError: zB=float('nan')
        out[s]=(O,zA,zB)
    O,zA,zB=out['Milky Way']; ok=0<zA<0.135; inwin+=ok; res[lab]=out
    print(f"{lab:48s} {DH(0):9.3f} {O:10.4f} {zA:+8.4f} {zB:+8.4f} {tlab(zA):>14s} {'yes' if ok else 'no':>7s} {out['group'][1]-zA:+13.4f}"+("" if mono else "  (y not monotone)"))
print(f"\nLaws with a Milky Way switch inside the window: {inwin} of {len(LAWS)}")
print("\nP11 by system (Omega_L at the switch; z_T Planck 2018; time before today):")
for s,_ in SYS:
    O,zA,zB=res[LAWS[0][0]][s]; print(f"   {s:9s}: Omega_L,sw = {O:.4f}, z_T = {zA:.4f} (B {zB:.4f}), {age(0)-age(zA):.3f} Gyr ago")
O1,z1,_=res[LAWS[0][0]]['Milky Way']; O2,z2,_=res[LAWS[0][0]]['group']
print(f"   group switches {1e3*(age(z1)-age(z2)):.0f} Myr before a Milky Way-mass galaxy; at equal wall speed the group wall leads by "
      f"{0.8437*1e3*(age(z1)-age(z2)):.0f} kpc at any later epoch")
print("\nGroup lead over the Milky Way (Myr) by law, at Planck 2018 (laws with both switches in the past):")
for lab,_,_ in LAWS:
    a,b=res[lab]['Milky Way'][1],res[lab]['group'][1]
    if a>0 and b>0: print(f"   {lab:48s} {1e3*(age(a)-age(b)):6.0f} Myr")
