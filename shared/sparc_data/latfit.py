import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, glob, os, sys
sys.path.insert(0,WORK)
exec(open(WORK+'/qlat2.py').read())
a0p=0.862e-10*3.086e19/1e6   # (km/s)^2/kpc, P6 value
# lattice open-phase table (per-edge P3, W=6)
try: T=np.load('latlaw.npy')
except Exception:
    Ds=np.concatenate([np.logspace(-3,0,25),np.linspace(1.1,3.748,20)])
    Qs=np.array([Q(d,6,m1=1,p1=1.0) for d in Ds]); T=np.vstack([Ds,Qs]); np.save('latlaw.npy',T)
Ds,Qs=T; Dm=3.748
yo=Qs*Ds   # g_N/a0 along open branch
def law(name,sig=0.0):
    yy=np.logspace(-4,4,4000)
    if name=='gd':
        Z=lambda D:1+D+D**6/729; Dg=np.logspace(-6,4,20001); X=(1-1/Z(Dg))*Dg
        D=np.interp(yy,X,Dg); g=np.where(D<=2.2943,D,yy+0.65665)
    else:
        D=np.interp(np.log(yy),np.log(yo),np.log(Ds)); D=np.exp(D); g=D.copy()
        top=yo[-1]; above=yy>top
        if name=='cap': g[above]=yy[above]+(Dm-top)
        elif name=='mix':
            g[above]=np.maximum(Dm,yy[above])
        g[yy<yo[0]]=np.sqrt(yy[yy<yo[0]]*yo[0]/Ds[0]**2)*Ds[0]/np.sqrt(yo[0]) if False else g[yy<yo[0]]
    if sig>0:
        d=np.log(g/yy); ly=np.log10(yy); k=np.exp(-0.5*((ly[:,None]-ly[None,:])/sig)**2); k/=k.sum(1,keepdims=True)
        d=k@d; g=yy*np.exp(d)
    return yy,g
tab={}
for line in open('6c048959-SPARC_Lelli2016c.mrt').read().splitlines()[98:]:
    p=line.split()
    if len(p)<18: continue
    tab[p[0]]=dict(inc=float(p[5]),Q=int(p[17]))
gals=[]
for f in sorted(glob.glob('rot/*.dat')):
    name=os.path.basename(f).replace('_rotmod.dat',''); t=tab.get(name)
    if t is None or t['Q']==3 or t['inc']<30: continue
    d=np.loadtxt(f); ok=(d[:,0]>0)&(d[:,2]>0); gals.append((name,d[ok]))
Ygrid=np.exp(np.linspace(np.log(0.15),np.log(1.5),60))
def fitall(yy,g,a0=a0p,detail=False):
    tot=0; Ys=[]; inner=[]
    for name,d in gals:
        r,v,ev,vg,vd,vb=d[:,0],d[:,1],d[:,2],d[:,3],d[:,4],d[:,5]
        best=(np.inf,0,None)
        for Y in Ygrid:
            vb2=np.sign(vg)*vg**2+Y*vd**2+1.4*Y*vb**2; gb=np.maximum(vb2,1e-6)/r
            gm=a0*np.interp(gb/a0,yy,g); vm=np.sqrt(gm*r)
            c=np.sum(((vm-v)/np.sqrt(ev**2+(0.03*v)**2))**2)+(np.log10(Y/0.5)/0.1)**2
            if c<best[0]: best=(c,Y,(gb,v**2/r,gm))
        tot+=best[0]; Ys.append(best[1]); inner.append(best[2])
    gb=np.concatenate([x[0] for x in inner]); go=np.concatenate([x[1] for x in inner]); gm=np.concatenate([x[2] for x in inner])
    res=np.log10(go/gm); gbm=gb*1e6/3.086e19
    bins=[(-12.5,-11),(-11,-10.5),(-10.5,-10),(-10,-9.5),(-9.5,-9),(-9,-8)]
    rb=[np.median(res[(np.log10(gbm)>=lo)&(np.log10(gbm)<hi)]) for lo,hi in bins]
    return tot,np.median(Ys),rb
if __name__=='__main__':
    print("galaxies",len(gals))
    for lab,args in [("GD now (single+0.657)",('gd',0)),("lattice open + cap",('cap',0)),("lattice open + mixed, sharp",('mix',0)),
                     ("mixed, rounded 0.1 dex",('mix',0.1)),("mixed, rounded 0.2 dex",('mix',0.2)),("mixed, rounded 0.3 dex",('mix',0.3))]:
        yy,g=law(*args); tot,Ym,rb=fitall(yy,g)
        print(f"{lab:28s} chi2+prior={tot:8.0f}  median Y_disk={Ym:.2f}  resid(dex) by log gbar bins: "+" ".join("%+.3f"%x for x in rb),flush=True)
