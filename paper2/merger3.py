# Toy merger of two converted Milky Way-like galaxies.
# Components per galaxy: stars+gas (Plummer), phantom inside the wall (rho ~ r^-2, r<63 kpc), droplets outside (r^-3-ish shell to 200 kpc).
# Model "TC": phantom of different frame domains cannot interpenetrate: cross-domain phantom pairs within h are brought to a
# common velocity (momentum conserved, energy removed). Model "free": no drag (LCDM-like interpenetration).
import numpy as np, sys
from scipy.spatial import cKDTree
G=4.30091e-6; rng=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 1)
mode=sys.argv[1]; Ns,Np,Nd=300,600,600
Ms,Mp,Md=7e10,3.8e11,4.6e11; a_s=4.0; Rw=63.0; Rout=200.0
def plummer(n,a):
    u=rng.random(n); r=a/np.sqrt(u**(-2/3)-1); r=np.minimum(r,60); return r
def iso(n,r1,r2): return r1+(r2-r1)*rng.random(n)          # rho ~ r^-2 -> M(r) linear
def shell3(n,r1,r2):                                       # rho ~ r^-3 -> uniform in ln r
    return r1*np.exp(np.log(r2/r1)*rng.random(n))
def iso_dirs(r):
    v=rng.normal(size=(len(r),3)); v/=np.linalg.norm(v,axis=1)[:,None]; return v*r[:,None]
def Menc(r):  # total enclosed mass of one galaxy, for velocity dispersions
    return Ms*r**3/(r**2+a_s**2)**1.5+Mp*np.minimum(r/Rw,1)+np.where(r>Rw,Md*np.log(np.minimum(r,Rout)/Rw)/np.log(Rout/Rw),0)
def galaxy():
    rs=plummer(Ns,a_s); rp=iso(Np,0.5,Rw); rd=shell3(Nd,Rw,Rout)
    pos=np.vstack([iso_dirs(rs),iso_dirs(rp),iso_dirs(rd)]); r=np.r_[rs,rp,rd]
    sig=np.sqrt(G*Menc(r)/(2*r)); vel=rng.normal(size=(len(r),3))*sig[:,None]/np.sqrt(1.0)*np.sqrt(2/3)
    mass=np.r_[np.full(Ns,Ms/Ns),np.full(Np,Mp/Np),np.full(Nd,Md/Nd)]
    typ=np.r_[np.zeros(Ns,int),np.ones(Np,int),2*np.ones(Nd,int)]
    vel-=np.average(vel,axis=0,weights=mass); pos-=np.average(pos,axis=0,weights=mass)
    return pos,vel,mass,typ
p1,v1,m1,t1=galaxy(); p2,v2,m2,t2=galaxy()
D0=300.0; b=float(sys.argv[3]) if len(sys.argv)>3 else 30.0
Mt=m1.sum(); vrel=np.sqrt(2*G*2*Mt/D0)*0.9                 # slightly bound
p1+=[-D0/2,-b/2,0]; p2+=[D0/2,b/2,0]; v1+=[vrel/2,0,0]; v2+=[-vrel/2,0,0]
pos=np.vstack([p1,p2]); vel=np.vstack([v1,v2]); mass=np.r_[m1,m2]; typ=np.r_[t1,t2]; gal=np.r_[np.zeros(len(m1),int),np.ones(len(m2),int)]
eps=np.where(typ==0,1.0,3.0)
def acc(pos):
    d=pos[None,:,:]-pos[:,None,:]; r2=(d**2).sum(-1)+eps[None,:]**2
    return G*(d*(mass[None,:]/r2**1.5)[:,:,None]).sum(1)
dt=0.002; T=2.6; nstep=int(T/dt); h=6.0          # time unit kpc/(km/s) = 0.978 Gyr
a=acc(pos); Ediss=0.0; out=[]
ph=np.where(typ==1)[0]
for it in range(nstep):
    vel+=0.5*dt*a; pos+=dt*vel; a=acc(pos); vel+=0.5*dt*a
    if mode=='TC':
        tree=cKDTree(pos[ph]); pairs=tree.query_pairs(h,output_type='ndarray')
        if len(pairs):
            i,j=ph[pairs[:,0]],ph[pairs[:,1]]; cross=gal[i]!=gal[j]; i,j=i[cross],j[cross]
            # elastic, isotropising collisions between phantom of different frame domains (energy kept as random motion)
            order=rng.permutation(len(i)); seen=set(); ii=[]; jj=[]
            for k in order:
                x,y=i[k],j[k]
                if x in seen or y in seen: continue
                seen.add(x); seen.add(y); ii.append(x); jj.append(y)
            if ii:
                ii=np.array(ii); jj=np.array(jj); vc=(vel[ii]+vel[jj])/2; dv=np.linalg.norm(vel[ii]-vel[jj],axis=1)
                Ediss+=0.0
                nhat=rng.normal(size=(len(ii),3)); nhat/=np.linalg.norm(nhat,axis=1)[:,None]
                vel[ii]=vc+0.5*dv[:,None]*nhat; vel[jj]=vc-0.5*dv[:,None]*nhat
                Ediss+=len(ii)
    if it%25==0:
        row=[it*dt*0.978]
        for g in (0,1):
            for k in (0,1,2):
                s=(gal==g)&(typ==k); row+=list(np.average(pos[s],axis=0,weights=mass[s]))
        row.append(Ediss); out.append(row)
np.save(f'merger_{mode}_{b:.0f}.npy',np.array(out))
o=np.array(out); t=o[:,0]
st=lambda g: o[:,1+9*g:4+9*g]; phc=lambda g: o[:,4+9*g:7+9*g]
sep_s=np.linalg.norm(st(0)-st(1),axis=1); sep_p=np.linalg.norm(phc(0)-phc(1),axis=1)
off=np.maximum(np.linalg.norm(st(0)-phc(0),axis=1),np.linalg.norm(st(1)-phc(1),axis=1))
tp=t[np.argmin(sep_s[:len(t)//2])]
print(f"{mode} b={b}: first stellar pericentre at {tp:.2f} Gyr (sep {sep_s.min():.1f} kpc); max star-phantom offset {off.max():.1f} kpc at {t[np.argmax(off)]:.2f} Gyr")
for tt in (tp-0.2,tp,tp+0.1,tp+0.2,tp+0.4,tp+0.8,tp+1.5):
    k=np.argmin(abs(t-tt)); print(f"   t={t[k]:.2f}: star sep {sep_s[k]:6.1f}  phantom sep {sep_p[k]:6.1f}  star-phantom offset {off[k]:5.1f} kpc")
merged=np.where((sep_s<10)&(t>tp))[0]
print(f"   stars stay within 10 kpc from {t[merged[0]]:.2f} Gyr" if len(merged) else "   not merged within run")
print(f"   collisions: {o[-1,-1]:.0f}")
