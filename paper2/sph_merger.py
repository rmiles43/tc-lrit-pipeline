# Hydrodynamic toy merger: phantom as an ideal gas (gamma=5/3; its "pressure" is the random flow of the vortex tangle),
# stars and droplets collisionless. SPH (cubic spline, 32 neighbours, Monaghan viscosity) + direct-sum gravity.
import numpy as np, sys
from scipy.spatial import cKDTree
G=4.30091e-6; rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 1)
b=float(sys.argv[2]) if len(sys.argv)>2 else 30.0
Ns,Ng,Nd=300,800,600; Ms,Mp,Md=7e10,3.8e11,4.6e11; a_s=4.0; Rw=63.0; Rout=200.0; gam=5/3
def Menc(r): return Ms*r**3/(r**2+a_s**2)**1.5+Mp*np.minimum(r/Rw,1)+np.where(r>Rw,Md*np.log(np.minimum(r,Rout)/Rw)/np.log(Rout/Rw),0)
def dirs(r): v=rng.normal(size=(len(r),3)); v/=np.linalg.norm(v,axis=1)[:,None]; return v*r[:,None]
rr=np.linspace(0.3,Rout,4000); rho_g=Mp/(4*np.pi*Rw*rr**2)*(rr<=Rw)
# hydrostatic temperature of the phantom gas: P(r) = int_r^Rw rho g dr  (P=0 at the wall; droplet flux ~ negligible here)
g=G*Menc(rr)/rr**2; Pg=np.cumsum((rho_g*g)[::-1]*np.gradient(rr)[::-1])[::-1]; Pg=Pg-Pg[np.searchsorted(rr,Rw)]
T=np.where(rr<Rw,np.maximum(Pg,0)/np.maximum(rho_g,1e-30),0)       # P/rho = (gamma-1) u
def galaxy():
    u=rng.random(Ns); rs=np.minimum(a_s/np.sqrt(u**(-2/3)-1),60)
    rg=0.5+(Rw-0.5)*rng.random(Ng); rd=Rw*np.exp(np.log(Rout/Rw)*rng.random(Nd))
    r=np.r_[rs,rg,rd]; pos=np.vstack([dirs(rs),dirs(rg),dirs(rd)])
    sig=np.sqrt(G*Menc(r)/(2*r))*np.sqrt(2/3); vel=rng.normal(size=(len(r),3))*sig[:,None]
    vel[Ns:Ns+Ng]=0.0                                                  # gas: at rest, supported by pressure
    m=np.r_[np.full(Ns,Ms/Ns),np.full(Ng,Mp/Ng),np.full(Nd,Md/Nd)]; t=np.r_[np.zeros(Ns,int),np.ones(Ng,int),2*np.ones(Nd,int)]
    uu=np.zeros(len(r)); uu[Ns:Ns+Ng]=np.interp(rg,rr,T)/(gam-1)
    vel-=np.average(vel,axis=0,weights=m); pos-=np.average(pos,axis=0,weights=m)
    return pos,vel,m,t,uu
P1=galaxy(); P2=galaxy(); D0=300.0; Mt=P1[2].sum(); vrel=np.sqrt(2*G*2*Mt/D0)*0.9
pos=np.vstack([P1[0]+[-D0/2,-b/2,0],P2[0]+[D0/2,b/2,0]]); vel=np.vstack([P1[1]+[vrel/2,0,0],P2[1]+[-vrel/2,0,0]])
mass=np.r_[P1[2],P2[2]]; typ=np.r_[P1[3],P2[3]]; u=np.r_[P1[4],P2[4]]; gal=np.r_[np.zeros(len(P1[2]),int),np.ones(len(P2[2]),int)]
eps=np.where(typ==0,1.0,3.0); gi=np.where(typ==1)[0]; K=32
def W(r,h):   # cubic spline, 3D, support 2h
    q=r/h; s=1/(np.pi*h**3); return s*np.where(q<1,1-1.5*q**2+0.75*q**3,np.where(q<2,0.25*(2-q)**3,0))
def dW(r,h):
    q=r/h; s=1/(np.pi*h**4); return s*np.where(q<1,-3*q+2.25*q**2,np.where(q<2,-0.75*(2-q)**2,0))
def grav(pos):
    d=pos[None,:,:]-pos[:,None,:]; r2=(d**2).sum(-1)+eps[None,:]**2
    return G*(d*(mass[None,:]/r2**1.5)[:,:,None]).sum(1)
def hydro(pos,vel,u):
    x=pos[gi]; v=vel[gi]; m=mass[gi]; uu=u[gi]
    tree=cKDTree(x); dist,idx=tree.query(x,k=K+1); h=np.maximum(dist[:,-1]/2,0.3)
    I=np.repeat(np.arange(len(x)),K+1); J=idx.ravel(); hij=0.5*(h[I]+h[J])
    rij=np.linalg.norm(x[I]-x[J],axis=1)
    rho=np.bincount(I,weights=m[J]*W(rij,hij),minlength=len(x))
    P=(gam-1)*rho*uu; cs=np.sqrt(gam*np.maximum(P,0)/rho)
    dx=x[I]-x[J]; dv=v[I]-v[J]; vr=(dx*dv).sum(1)
    mu=np.where(vr<0,hij*vr/(rij**2+0.01*hij**2),0); csij=0.5*(cs[I]+cs[J]); rhoij=0.5*(rho[I]+rho[J])
    Pi=(-1.0*csij*mu+2.0*mu**2)/rhoij
    gW=dW(rij,hij)[:,None]*dx/np.maximum(rij,1e-9)[:,None]
    coef=m[J]*(P[I]/rho[I]**2+P[J]/rho[J]**2+Pi)
    a=np.zeros_like(x)
    for k in range(3): a[:,k]=-np.bincount(I,weights=coef*gW[:,k],minlength=len(x))
    du=np.bincount(I,weights=m[J]*(P[I]/rho[I]**2+0.5*Pi)*(dv*gW).sum(1),minlength=len(x))
    dtc=np.min(h/(cs+np.linalg.norm(v,axis=1)+1e-3))
    A=np.zeros_like(pos); A[gi]=a; DU=np.zeros_like(u); DU[gi]=du
    return A,DU,dtc
T_end=2.6; t=0.0; out=[]; a=grav(pos); ah,du,dtc=hydro(pos,vel,u); nstep=0
while t<T_end:
    dt=min(0.004,0.3*dtc)
    vel+=0.5*dt*(a+ah); u=np.maximum(u+0.5*dt*du,0); pos+=dt*vel
    a=grav(pos); ah,du,dtc=hydro(pos,vel,u)
    vel+=0.5*dt*(a+ah); u=np.maximum(u+0.5*dt*du,0); t+=dt; nstep+=1
    if nstep%20==0:
        row=[t*0.978]
        for gg in (0,1):
            for k in (0,1,2):
                s=(gal==gg)&(typ==k); row+=list(np.average(pos[s],axis=0,weights=mass[s]))
        out.append(row)
o=np.array(out); np.save(f'sph_{b:.0f}.npy',o); tt=o[:,0]
st=lambda g: o[:,1+9*g:4+9*g]; ph=lambda g: o[:,4+9*g:7+9*g]
ss=np.linalg.norm(st(0)-st(1),axis=1); sp=np.linalg.norm(ph(0)-ph(1),axis=1)
off=np.maximum(np.linalg.norm(st(0)-ph(0),axis=1),np.linalg.norm(st(1)-ph(1),axis=1))
k0=np.argmin(ss[:len(tt)//2]); tp=tt[k0]
print(f"SPH b={b}: steps {nstep}; first stellar pericentre {tp:.2f} Gyr (sep {ss[k0]:.1f}); max star-phantom offset {off.max():.1f} kpc at {tt[np.argmax(off)]:.2f} Gyr")
for x in (tp-0.2,tp,tp+0.1,tp+0.2,tp+0.4,tp+0.8,tp+1.4):
    k=np.argmin(abs(tt-x)); print(f"   t={tt[k]:.2f}: star sep {ss[k]:6.1f} phantom sep {sp[k]:6.1f} offset {off[k]:5.1f}")
mg=np.where((ss<10)&(tt>tp))[0]; print(f"   stars within 10 kpc from {tt[mg[0]]:.2f} Gyr" if len(mg) else "   not merged")
