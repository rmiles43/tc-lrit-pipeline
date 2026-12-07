import numpy as np, glob, os
exec(open('fit2.py').read().split('o=np.array(out')[0].replace("print(","(lambda *a,**k:None)("))
o=np.array(out,dtype=object)
Yt={row[0]:(row[7],row[9]) for row in o}
pts=[]
worst=[]
for f in sorted(glob.glob('rot/*.dat')):
    name=os.path.basename(f).replace('_rotmod.dat','')
    if name not in Yt: continue
    d=np.loadtxt(f); r,v,ev,vg,vd,vb=d[:,0],d[:,1],d[:,2],d[:,3],d[:,4],d[:,5]
    ok=(r>0)&(ev>0); r,v,ev,vg,vd,vb=r[ok],v[ok],ev[ok],vg[ok],vd[ok],vb[ok]
    for j,(Y,fn) in enumerate([(Yt[name][0],g_tc),(Yt[name][1],g_pl)]):
        gb=np.maximum(np.sign(vg)*vg**2+Y*vd**2+1.4*Y*vb**2,1e-6)/r
        for i in range(len(r)): pts.append((j,gb[i],v[i]**2/r[i],fn(gb[i])))
P=np.array(pts); conv=1e6/3.086e19
for j,lab in [(0,"TC"),(1,"plateau")]:
    m0=P[:,0]==j; gb=P[m0,1]*conv; res=np.log10(P[m0,2])-np.log10(P[m0,3])
    line=[]
    for lo,hi in [(-12.5,-11),(-11,-10),(-10,-9.5),(-9.5,-9),(-9,-8)]:
        m=(np.log10(gb)>=lo)&(np.log10(gb)<hi); line.append("%+.3f(%d)"%(np.median(res[m]),m.sum()))
    print("%-8s residual log(gobs/gpred) by log g_bar bins [-12.5,-11),[-11,-10),[-10,-9.5),[-9.5,-9),[-9,-8):"%lab," ".join(line), " scatter=%.3f dex"%np.std(res))
dif=o[:,3].astype(float)-o[:,2].astype(float); idx=np.argsort(dif)[::-1][:6]
print("largest plateau penalties:",[(o[i,0],round(dif[i])) for i in idx])
print("largest plateau gains:",[(o[i,0],round(dif[i])) for i in np.argsort(dif)[:6]])
