import numpy as np, sys; sys.path.insert(0,'/home/claude/work/xr/ad'); sys.path.insert(0,'/home/claude/work/xr')
import adlaw as AL, traffic2 as T, mwshape as W
G=T.G
for kind in ('single','adopted'):
    AL.setlaw(0.862 if kind=='adopted' else 0.90,kind)
    for Mh in (1.0e12,1.2e12,1.5e12):
        S=W.build(7e10,Mh,W.cD(Mh)); r=S['r']
        row=[]
        for t in (0.54,10.0):
            M,rw=W.v1mass(S,t=t); row.append((rw,[np.sqrt(G*np.interp(x,r,M)/x) for x in (150,200,300)]))
        print(f"{kind} M200={Mh:.1e}: wall today {row[0][0]:.0f} kpc, after 10 Gyr {row[1][0]:.0f}; v(150/200/300) today "+'/'.join('%.0f'%v for v in row[0][1]),flush=True)
