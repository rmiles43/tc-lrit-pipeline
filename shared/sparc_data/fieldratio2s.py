"""Per-galaxy ratio of midplane g under (i) Eq.18 round phantom and (ii) local QUMOND (Eq.17-type)
to the algebraic midplane law nu(g_N,mid) g_N,mid, on an a0 grid, at nominal Yd=0.5, Yb=0.7, catalogue D."""
import numpy as np, os, sys
from scipy.optimize import nnls
from multiprocessing import Pool
from rings import ring_force, G
Zf=lambda D:1+D+D**6/729
Dg=np.logspace(-7,5,200001); Yg=(1-1/Zf(Dg))*Dg
import plat
SPL=float(__import__('os').environ.get('SPL','0.657'))
def nu(y):
    return plat.nu_s(y,SPL)
def nu_old(y):
    y=np.maximum(y,1e-12); D=np.exp(np.interp(np.log(y),np.log(Yg),np.log(Dg)))
    return np.where(D>=2.29,1+0.657/y,D/y)
RD={}
for l in open('6c048959-SPARC_Lelli2016c.mrt').read().splitlines()[98:]:
    p=l.split()
    if len(p)>=18: RD[p[0]]=float(p[11])
YG=np.array([0.15,0.22,0.32,0.45,0.6,0.8,1.05,1.4])
A0=np.array([0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.35,1.5])
CONV=1e-10*3.086e19/1e6
Yd,Yb=0.5,0.7
def build(name,d=None,Rd=None):
    if d is None: d=np.loadtxt('rot/%s_rotmod.dat'%name)
    d=d[(d[:,0]>0)&(d[:,2]>0)]
    r,vg,vd,vb,SBd=d[:,0],d[:,3],d[:,4],d[:,5],d[:,6]
    Rl=r.max(); Rd=Rd or RD.get(name,Rl/5) or Rl/5; zsoft=0.1*Rd
    # ---- source rings
    e=np.concatenate([np.linspace(0,2*Rl,301),np.geomspace(2*Rl*1.01,4*Rl,40)]); a=0.5*(e[1:]+e[:-1]); area=np.pi*(e[1:]**2-e[:-1]**2)
    # stars: log-interp SB, exponential extrapolation from outer third
    good=SBd>0
    if good.sum()>=2:
        rr=r[good]; ls=np.log(SBd[good]); k=max(2,len(rr)//3)
        sl=np.polyfit(rr[-k:],ls[-k:],1)[0]; sl=min(sl,-0.05/Rl)
        Ls=np.where(a<=rr.max(),np.interp(a,rr,ls),ls[-1]+sl*(a-rr.max()))
        Ls=np.where(a<rr.min(),ls[0],Ls)
        Ss=np.exp(Ls)*1e6   # Lsun/kpc^2
    else: Ss=np.zeros_like(a)
    ms=Ss*area   # luminosity per ring (Upsilon=1)
    # gas: NNLS on rings out to 2 Rl against signed Vgas^2/r
    nodes=np.concatenate([[0],r,Rl*np.array([1.15,1.3,1.5,1.75,2.0])])
    B=np.zeros((len(a),len(nodes)))
    for j in range(len(nodes)):
        e1=np.zeros(len(nodes)); e1[j]=1; B[:,j]=np.interp(a,nodes,e1,right=0)*area
    FRm,_=ring_force(r[:,None],zsoft,a[None,:])
    Kg=G*FRm@B; tgt=np.sign(vg)*vg**2/r
    sc=np.abs(tgt).max()+1e-12; Kn=Kg/sc
    lam=float(sys.argv[3]) if len(sys.argv)>3 else 0.002
    L=np.diff(np.eye(len(nodes)),2,axis=0); L=L*lam*np.linalg.norm(Kn)/np.sqrt(len(nodes))
    amp,_=nnls(np.vstack([Kn,L]),np.concatenate([tgt/sc,np.zeros(L.shape[0])]),maxiter=20000)
    mg=B@amp
    # bulge (spherical) enclosed mass, Upsilon=1
    Mb=vb**2*r/G
    def Mbul(x):
        x=np.asarray(x); return np.interp(x,np.concatenate([[0],r]),np.concatenate([[0],Mb]),right=Mb[-1] if len(Mb) else 0)
    def gfield(R,z,ys=Yd):   # baryonic N-field, inward-radial and toward-plane components (z>=0)
        z=np.asarray(z); ze_=np.sqrt(z**2+zsoft**2)
        FR,Fz=ring_force(np.asarray(R)[...,None],ze_[...,None],a); Fz=Fz*(z/ze_)[...,None]
        m=ys*ms+mg
        gR=G*(FR*m).sum(-1); gz=G*(Fz*m).sum(-1)
        rs=np.hypot(R,z); gb=G*1.4*ys*Mbul(rs)/np.maximum(rs,1e-9)**2
        gR=gR+gb*R/np.maximum(rs,1e-9); gz=gz+gb*z/np.maximum(rs,1e-9)
        return gR,gz
    # checks: star rings vs Vdisk, gas vs Vgas
    FR0,_=ring_force(r[:,None],zsoft,a[None,:])
    vds=np.sqrt(np.maximum(G*(FR0*ms).sum(1)*r,0)); vgs=G*(FR0*mg).sum(1)*r
    chk=(np.median(vds[vd>0]/vd[vd>0]) if (vd>0).any() else np.nan, np.median(np.abs(np.sign(vgs)*np.sqrt(np.abs(vgs))-vg))/max(np.abs(vg).max(),1))
    # midplane
    gRm0,_=gfield(r,1e-3*Rl*np.ones_like(r),0.); gRm1,_=gfield(r,1e-3*Rl*np.ones_like(r),1.); gRm1=gRm1-gRm0
    # spheres at data radii
    th=np.linspace(1e-3,np.pi/2-1e-3,64)
    Rs=r[:,None]*np.sin(th)[None,:]; zs=r[:,None]*np.cos(th)[None,:]
    gRs0,gzs0=gfield(Rs,zs,0.); gRs1,gzs1=gfield(Rs,zs,1.); gRs1-=gRs0; gzs1-=gzs0
    # QUMOND grid
    Re=np.concatenate([np.linspace(0,2.5*Rl,376),np.geomspace(2.5*Rl*1.02,40*Rl,70)]); Rc=0.5*(Re[1:]+Re[:-1]); dR=np.diff(Re)
    ze=np.concatenate([[1e-3*Rl],np.geomspace(4e-3*Rl,40*Rl,90)]); zc=0.5*(ze[1:]+ze[:-1]); dz=np.diff(ze)
    PR=Rc[:,None]*np.ones((1,len(ze))); PZ=np.ones((len(Rc),1))*ze[None,:]
    gRg0,gzg0=gfield(PR,PZ,0.); gRg1,gzg1=gfield(PR,PZ,1.); gRg1-=gRg0; gzg1-=gzg0
    Kv,_=ring_force(r[:,None,None],np.sqrt(zc[None,None,:]**2+(dR[None,:,None]/2)**2),Rc[None,:,None])  # ring at height zc, point on midplane
    Ks,_=ring_force(r[:,None],dR[None,:]/2,Rc[None,:])
    out={}
    for A in A0:
      for Y in YG:
          gm=gRm0+Y*gRm1; gRs=gRs0+Y*gRs1; gzs=gzs0+Y*gzs1; gRg=gRg0+Y*gRg1; gzg=gzg0+Y*gzg1
          a0=A*CONV
          alg=nu(gm/a0)*gm
          g=np.hypot(gRs,gzs); f=(nu(g/a0)-1)
          flux=(f*(gRs*np.sin(th)+gzs*np.cos(th)))  # inward radial component of (nu-1)gN
          Mph=2*2*np.pi*r**2*np.trapezoid(flux*np.sin(th)[None,:],th,axis=1)/(4*np.pi*G)
          rnd=gm+G*Mph/r**2
          gg=np.hypot(gRg,gzg); fg=nu(gg/a0)-1
          FR=-fg*gRg; Fz=-fg*gzg          # signed components (outward R, +z) of (nu-1) gN
          FRc=0.5*(FR[:,1:]+FR[:,:-1]);
          dRF=np.gradient(Rc[:,None]*FRc,Rc,axis=0)/Rc[:,None]; dzF=np.diff(Fz,axis=1)/dz[None,:]
          rho=-(dRF+dzF)/(4*np.pi*G)
          Sig=2*fg[:,0]*gzg[:,0]/(4*np.pi*G)
          mvol=2*rho*(2*np.pi*Rc[:,None]*dR[:,None]*dz[None,:])
          gv=G*(Kv*mvol[None,:,:]).sum((1,2)); gs=G*(Ks*(Sig*2*np.pi*Rc*dR)[None,:]).sum(1)
          qm=gm+gv+gs
          out[(A,Y)]=(rnd/alg,qm/alg)
    return name,r,out,chk
if __name__=='__main__':
    import marg as M
    names=[n for n in M.tab if M.tab[n]['Q']<3 and M.tab[n]['inc']>=30 and os.path.exists('rot/%s_rotmod.dat'%n)]
    fgq={n:1.33*M.tab[n]['MHI']/(1.33*M.tab[n]['MHI']+0.5*M.tab[n]['L']) for n in names}
    names=[n for n in names if fgq[n]<=0.5]
    with Pool(int(sys.argv[1])) as p: res=p.map(build,names,chunksize=2)
    np.save('fieldratio2_s%s.npy'%SPL,np.array(res,dtype=object),allow_pickle=True)
