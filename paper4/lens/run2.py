exec(open('lens/model.py').read())
from scipy.integrate import quad
Hs=lambda z: H0*E(z)/3.0857e19   # 1/s
age=lambda z: quad(lambda x:1/((1+x)*Hs(x)),z,np.inf)[0]/3.156e16  # Gyr
cK=2.998e5
def setup(z,M200=2e13,c=5,fst=0.02,fgr=0.10,fbp=0.035):
    Mnfw,r200=nfw_M(M200,c,z)
    Mstar=nfw_M(fst*M200,c,z)[0]
    gr=beta_M(fgr*M200,0.1*r200,r200)
    gp=beta_M(max(fbp-fst,1e-4)*M200,0.1*r200,r200) if fbp>fst else 0*r
    Mstar_p=Mstar*min(1,fbp/fst)
    Mdm=Mnfw*(1-fst-fgr)
    return dict(r200=r200,Mr=Mstar+gr,Mp=Mstar_p+gp,Mdm=Mdm)
def tc(Mb,Mdm,fconv=1.0,rf=np.inf):
    conv=fconv*np.where(r<rf,Mdm,np.interp(min(rf,r.max()),r,Mdm))   # condensate converted inside the front
    budget=conv[-1]; kept=Mdm-conv; MN=Mb+kept
    y=np.maximum(G*MN/r**2/a0,1e-12); nu=nu_tc(y)
    ph=np.minimum((nu-1)*MN,budget)
    return MN+ph
def mond(Mb):
    return Mb*nu_simple(np.maximum(G*Mb/r**2/a0,1e-12))
def ratios(z,fbp=0.035,fconv=1.0,rf=np.inf):
    s=setup(z,fbp=fbp); D=lambda M:dsig(M,Rc)
    rich=D(s['Mdm']+s['Mr'])
    return dict(L=ratio(D(s['Mdm']+s['Mp']),rich), M=ratio(D(mond(s['Mp'])),D(mond(s['Mr']))),
                T=ratio(D(tc(s['Mp'],s['Mdm'],fconv,rf)),rich), slopeT=np.polyfit(np.log(Rc),np.log(D(tc(s['Mp'],s['Mdm'],fconv,rf))),1)[0])
if __name__=="__main__":
    print("== instant conversion, z=0.035, vs gas-poor baryon fraction (gas-rich: 12%)")
    for fbp in (0.015,0.025,0.035,0.05):
        q=ratios(0.035,fbp); print(" f_b,poor=%.3f  LCDM %.2f  MOND %.2f  TC %.2f (slope %.2f)"%(fbp,q['L'],q['M'],q['T'],q['slopeT']))
    print("== Chain scenarios: convertible fraction of the dark component (instant), f_b,poor=0.035")
    for f in (1,0.75,0.5,0.25,0):
        print(" f_conv=%.2f TC %.2f"%(f,ratios(0.035,0.035,f)['T']))
    print("== front-limited conversion")
    eps=17.61; lb=8.5e-14; dp=1.68e-15
    v_old=cK*np.exp(-eps/3); v_new=cK*(lb/dp)**(1/3)*np.exp(-eps/3)
    print(" v_old=%.0f km/s, v_new=%.0f km/s"%(v_old,v_new))
    for zT,lab in ((0.061,"revised P10, groups"),(0.065,"fitted")):
      for v in (v_old,v_new):
        out=[]
        for zl in (0.025,0.035,0.045):
            dt=age(zl)-age(zT); rf=v*dt*3.156e16/3.0857e16  # kpc
            out.append((zl,rf,ratios(zl,0.035,1.0,rf)['T']))
        print(" z_T=%.3f (%s) v=%.0f: "%(zT,lab,v)+"; ".join("z=%.3f r_f=%.0f kpc TC=%.2f"%o for o in out))
