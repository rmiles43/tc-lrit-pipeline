import numpy as np, localrule as L, os
from scipy.optimize import brentq
T=L.T; G=T.G
def v2_curve(name,Yd,ac=True):
    d=np.loadtxt('rot/%s_rotmod.dat'%name); d=d[(d[:,0]>0)&(d[:,2]>0)]
    R,V,eV,Vg,Vd,Vb=d[:,0],d[:,1],d[:,2],d[:,3],d[:,4],d[:,5]
    vb2=Vg*np.abs(Vg)+Yd*Vd*np.abs(Vd)+0.7*Vb*np.abs(Vb); Mb=np.maximum(vb2,1e-3)*R/G
    vtc2=T.law(np.maximum(vb2,1e-3)/R)*R
    Ms=L.info[name]['L']*0.5; Mh=T.Mh_of(Ms); c=10**(0.905-0.101*np.log10(Mh*T.h/1e12))
    R200=(3*Mh/(4*np.pi*200*T.rho_c))**(1/3); rs=R200/c; m=lambda x: np.log(1+x)-x/(1+x)
    r=np.logspace(-1.5,np.log10(3*R200),800); Mbr=np.maximum.accumulate(np.interp(r,R,Mb,left=0,right=Mb[-1]))
    Mdm=T.fc*Mh*m(r/rs)/m(c)
    if ac:
        rf=np.array([brentq(lambda x: x*(np.interp(x,r,Mbr)+np.interp(ri,r,Mdm))-ri*np.interp(ri,r,Mdm/T.fc),1e-5,ri*5+1) for ri in r]); Mdm=np.interp(r,rf,Mdm)
    Mdm_R=np.interp(R,r,Mdm)
    # V2: surplus droplets stay where swept droplets exceed the TC phantom: M = Mb + max(M_ph,TC, M_drop)
    v2=np.sqrt(np.maximum(vtc2, G*(Mb+Mdm_R)/R))
    return R,V,eV,np.sqrt(vtc2),v2
Ys=[0.25,0.35,0.5,0.7,1.0]; names=[n for n in sorted(L.info) if os.path.exists('rot/%s_rotmod.dat'%n)]
ct=cv=0; worse=0; inner_frac=[]
for n in names:
    bt=bv=1e99
    for Y in Ys:
        R,V,eV,vt,v2=v2_curve(n,Y); lp=((np.log10(Y/0.5))/0.1)**2
        bt=min(bt,np.sum(((V-vt)/eV)**2)+lp); bv=min(bv,np.sum(((V-v2)/eV)**2)+lp)
    ct+=bt; cv+=bv; worse+=bv>bt+1
    R,V,eV,vt,v2=v2_curve(n,0.5); inner_frac.append(np.mean(v2>vt*1.01))
print('V2 (on-demand dissolution everywhere) on SPARC, Upsilon free: chi2 TC %.0f  V2 %.0f  delta %+.0f  (%.0f%%); galaxies worse: %d/%d'%(ct,cv,cv-ct,100*(cv-ct)/ct,worse,len(names)))
print('median fraction of rotation-curve points where surplus droplets raise v by >1%%: %.2f'%np.median(inner_frac))
