import numpy as np, sys
from scipy.integrate import quad
exec(open('lens/model.py').read().split('# --- plate force law')[0])
src=open('sparc_data/hyb.py').read(); src=src[:src.index("if __name__=='__main__'")]
import os; cwd=os.getcwd(); os.chdir('sparc_data'); exec(src); os.chdir(cwd)
yy,gg=lawH('D',L=0.8)
exec('def dsig' + open('lens/model.py').read().split('def dsig')[1].split('Rb=')[0])
a0=0.862e-10*3.0857e19/1e6
nu_ad=lambda y: np.interp(y,yy,gg)/np.maximum(y,1e-12)
def nu_simple(y): return 0.5+np.sqrt(0.25+1/y)
Hs=lambda z: H0*E(z)/3.0857e19; age=lambda z: quad(lambda x:1/((1+x)*Hs(x)),z,np.inf)[0]/3.156e16
vf_kpc_Gyr=825*1.0227
def setup(z,M200=2e13,c=5,fst=0.02,fgr=0.10,fbp=0.035):
    Mnfw,r200=nfw_M(M200,c,z); Mstar=nfw_M(fst*M200,c,z)[0]
    gr=beta_M(fgr*M200,0.1*r200,r200)
    gp=beta_M(max(fbp-fst,1e-4)*M200,0.1*r200,r200) if fbp>fst else 0*r
    Mp=Mstar*min(1,fbp/fst)+gp
    Mdm=Mnfw*(1-fst-fgr)          # droplets (non-baryonic share, as in the gas-rich halo)
    return dict(r200=r200,Mr=Mstar+gr,Mp=Mp,Mdm=Mdm)
def tc_wall(Mb,Md,rw):
    gN=G*Mb/r**2; Mcap=(nu_ad(gN/a0)-1)*Mb              # TC phantom capacity from the baryons (enclosed)
    Mdw=np.interp(rw,r,Md); Mo=np.minimum(Mcap,Mdw)       # bathtub filling from the centre, budget = droplets inside r_w
    Mcapw=np.interp(rw,r,Mo); shell=max(Mdw-Mcapw,0.0)    # surplus in transit at the edge (mass-neutral outside)
    Min=Mb+Mo; Mout=Mb+Md                                  # outside the wall: unconverted droplets, pre-switch mass
    return np.where(r<rw,Min,Mout+0*shell), shell, Mcapw, Mdw
def mond(Mb): return Mb*nu_simple(np.maximum(G*Mb/r**2/a0,1e-12))
Rb=np.geomspace(100,2000,9); Rc=np.sqrt(Rb[1:]*Rb[:-1]); wts=Rc**2
stack=lambda p,q: np.sum(wts*p*q)/np.sum(wts*q**2)
def run(zT,fbp,zl):
    s=setup(zl,fbp=fbp); rw=max(vf_kpc_Gyr*(age(zl)-age(zT)),0.0)
    R=np.array([120.0]); Rs=np.geomspace(30,min(0.9*rw,2000),6) if rw>60 else None
    Mt,shell,Mcw,Mdw=tc_wall(s['Mp'],s['Mdm'],rw) if rw>0 else (s['Mp']+s['Mdm'],0,0,0)
    rich=s['Mr']+s['Mdm']; lcdm_p=s['Mp']+s['Mdm']
    f=lambda M,RR: dsig(M,RR)
    out=dict(rw=rw,shell=shell,Mcw=Mcw,Mdw=Mdw)
    for lab,M in (('LCDM',lcdm_p),('TC',Mt)): out[lab+'120']=(f(M,R)/f(rich,R))[0]; out[lab+'stack']=stack(f(M,Rc),f(rich,Rc))
    out['MOND120']=(f(mond(s['Mp']),R)/f(mond(s['Mr']),R))[0]; out['MONDstack']=stack(f(mond(s['Mp']),Rc),f(mond(s['Mr']),Rc))
    if Rs is not None:
        out['slopeTC']=np.polyfit(np.log(Rs),np.log(f(Mt,Rs)),1)[0]; out['slopeL']=np.polyfit(np.log(Rs),np.log(f(lcdm_p,Rs)),1)[0]
    # ring: dsig profile just inside vs outside the wall
    if rw>80:
        Rr=np.array([0.8*rw,0.95*rw,1.1*rw,1.3*rw]); out['ring']=(f(Mt,Rr)/f(lcdm_p,Rr)).round(2)
    return out
if __name__=="__main__":
    zT=float(sys.argv[1]) if len(sys.argv)>1 else 0.062
    print(f"group switch z_T={zT}; v_f=825 km/s; adopted law a0=0.862, cap 0.8")
    for fbp,lab in ((0.035,'typical gas-poor (3.5%)'),(0.005,'baryon-poor (0.5%)')):
        print(' ',lab)
        for zl in (0.01,0.02,0.03,0.04,0.05):
            o=run(zT,fbp,zl)
            print(f"   z={zl}: r_w={o['rw']:.0f} kpc | ratio@120: TC {o['TC120']:.2f} LCDM {o['LCDM120']:.2f} MOND {o['MOND120']:.2f} | stacked 0.1-2 Mpc: TC {o['TCstack']:.2f} LCDM {o['LCDMstack']:.2f} MOND {o['MONDstack']:.2f}"
                  + (f" | slope inside: TC {o['slopeTC']:.2f} LCDM {o['slopeL']:.2f}" if 'slopeTC' in o else '')
                  + (f" | TC/LCDM at 0.8,0.95,1.1,1.3 r_w: {o['ring']}" if 'ring' in o else '')
                  + f" | droplets in r_w {o['Mdw']:.2e}, capacity filled {o['Mcw']:.2e}",flush=True)
    o=run(zT,0.035,0.09); print(f"  control z=0.09: r_w={o['rw']:.0f}, TC ratio@120 {o['TC120']:.2f} (LCDM {o['LCDM120']:.2f})")
