"""Paper III, Section 4: shape entropy of the switch nucleus and the shifted z_T."""
import numpy as np, pickle, os
from scipy.optimize import brentq
os.chdir(os.path.join(os.path.dirname(__file__),'..','sparc_data'))
src=open('hyb.py').read(); exec(src[:src.index("if __name__=='__main__'")])
yy,gg=lawH('D',L=0.8); Om,OL=0.315,0.685
E=lambda z: np.sqrt(Om*(1+z)**3+OL); OLz=lambda z: OL/E(z)**2
DH=lambda z: np.interp(np.pi*(1-OLz(z))/np.sqrt(OLz(z)),yy,gg)
D,go=np.load('../a0/lat_fopen.npy'); dg=lambda d: np.interp(d,D,go)-6*np.log(d/3)
D0=DH(0.036); h=1e-3; dBdD=-(np.log(dg(D0+h))-np.log(dg(D0-h)))/(2*h)*244
sc=pickle.load(open('../a0/shapecount_34_1.pkl','rb')); ns=np.array(sorted(sc)); wm=np.array([min(sc[n]) for n in ns])
lg=np.array([np.log(sc[n][min(sc[n])]) for n in ns])
pk=[(n,l) for n,l,a,b in zip(ns[1:],lg[1:],wm[:-1],wm[1:]) if b>a and n>=8]; pn=np.array([p[0] for p in pk]); pl=np.array([p[1] for p in pk])
for lab,f in (('ln n',np.log),('n^1/4',lambda x:x**0.25),('sqrt n',np.sqrt)):
    S=np.polyval(np.polyfit(f(pn),pl,1),f(200.)); z=brentq(lambda zz: DH(zz)-(D0+S/dBdD),0,0.5)
    print(f"S({lab}) at 200 triangles = {S:.1f} nats -> z_T = {z:.3f}; eps2 window shift +{S/32.3:.2f} nat")
