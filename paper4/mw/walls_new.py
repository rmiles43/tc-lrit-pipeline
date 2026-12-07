import numpy as np, sys; sys.path.insert(0,'/home/claude/work/xr/ad'); sys.path.insert(0,'/home/claude/work/xr')
import adlaw as AL, traffic2 as T, mwshape as W, v1sim as V
G=T.G; AL.setlaw(0.862,'adopted')
def wall(S,t,vf,seed=4):
    o=V.run(S,t,vf=vf,P=V.prep(S,N=10000,seed=seed,rsamp=3.0)); return o['rw']
for Mh in (1.0e12,1.2e12,1.5e12):
    S=W.build(7e10,Mh,W.cD(Mh))
    a=wall(S,0.54,1150.); b=wall(S,0.509,825.); c=wall(S,2.0,825.); d=wall(S,2.0,1150.)
    print(f"M200={Mh:.1e}: wall today old (0.54 Gyr, 1150) {a:.0f} kpc | new (0.509 Gyr, 825) {b:.0f} kpc | after 2 Gyr old {d:.0f} new {c:.0f}",flush=True)
