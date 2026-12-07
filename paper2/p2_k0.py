"""Paper II, Section 4: conversion rate k0 = v_f/(6 ell) and Damkohler numbers."""
import numpy as np
c=2.998e8; vf=c*np.exp(-17.69/3); Myr=3.156e13
for ell in (197.327/617*1e-15,1.68e-15,16.8e-15):
    k0=vf/ell/6; print(f"ell={ell*1e15:.2f} fm: k0={k0:.2e} /s, Da(1 Myr)={k0*Myr:.1e}")
print("barrier threshold at vertex clock:",round(np.log(c/1.68e-15*Myr),1),"nats")
