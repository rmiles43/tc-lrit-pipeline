import numpy as np
exec(open('latL.py').read().rsplit("if __name__",1)[0])
T={}
for line in open('6c048959-SPARC_Lelli2016c.mrt').read().splitlines()[98:]:
    p=line.split()
    if len(p)>=18: T[p[0]]=int(p[1])
sel=[(n,d) for n,d in gals if T.get(n,0)>=4 and not np.any(d[:,5]>0)]
print("bulgeless late types:",len(sel))
laws={'single+0.657':law('gd',0),'lattice+cap1.0':lawL(1.0)}
for Y in (0.2,0.3,0.5):
    out=[]
    for lab,(yy,g) in laws.items():
        tot=0; inner=[]
        for n,d in sel:
            r,v,ev,vg,vd=d[:,0],d[:,1],d[:,2],d[:,3],d[:,4]
            gb=np.maximum(np.sign(vg)*vg**2+Y*vd**2,1e-6)/r
            vm=np.sqrt(a0p*np.interp(gb/a0p,yy,g)*r); e=np.sqrt(ev**2+(0.03*v)**2)
            tot+=np.sum(((vm-v)/e)**2)
            m=gb*3.086e19/1e6/1e10*1e10>0  # all
            inner+=list(np.log10(v/vm))
        out.append(f"{lab}: chi2={tot:7.0f}, median log(Vobs/Vpred)={np.median(inner):+.3f}")
    print(f"Upsilon_disk={Y}: "+" | ".join(out))
