"""Paper II, Section 4: conversion drive Delta f at the switch and today, and the edge-speed factor."""
import numpy as np, os
os.chdir(os.path.join(os.path.dirname(__file__),'..','sparc_data'))
src=open('hyb.py').read(); exec(src[:src.index("if __name__=='__main__'")])
yy,gg=lawH('D',L=0.8); D,go=np.load('../a0/lat_fopen.npy')
dg=lambda d: np.interp(d,D,go)-6*np.log(d/3)
for lab,OL in (('switch z_T~0.058',0.647),('today',0.685)):
    y=np.pi*(1-OL)/np.sqrt(OL); d=np.interp(y,yy,gg)
    print(f"{lab}: Omega_L={OL} y_H={y:.3f} D_H={d:.3f} df/T={dg(d):.2f} nats, df={0.617*dg(d):.2f} GeV, V/v_f={1-np.exp(-dg(d)):.3f}")
