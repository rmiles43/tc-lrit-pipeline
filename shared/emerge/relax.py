import numpy as np, csv
import jeans as J
G=6.674e-11;kpc=3.086e19;a0=0.9e-10;Myr=3.156e13
out=J.run(2)
# add LVDB M31 (from m31run rows)
import m31run as M
out_m31=M.run(2,M.rows)
allo=[o for o in out if o[1]=='MW']+out_m31
t_since=550
res=[]
for o in allo:
    n,h,d,L,Re,s,em,ep,sT=o[:9]
    r=4/3*Re*kpc; sig=s*1e3
    g=3*sig**2/r; D=g/a0
    # K from TC at this D
    Z=1+D+D**6/729; Zp=1+6*D**5/729; K=1-(Z-D*Zp)/Z**2
    rho=9*sig**2/(4*np.pi*G*r**2)
    om2=4*np.pi*G*rho*K/(1-K) if K<1 else np.nan
    tau=1/np.sqrt(om2)/Myr if om2>0 else np.nan
    res.append((n,h,L,sT/s,D,tau,J.pull(sT,s,em,ep)))
res.sort(key=lambda x:x[5])
print("%-18s %4s %8s %6s %7s %8s %6s"%("name","host","L","TC/obs","D_dyn","tau_ph","pull"))
for x in res: print("%-18s %4s %8.1e %6.2f %7.4f %8.0f %+6.1f"%x)
rel=[x for x in res if x[5]<t_since]; unr=[x for x in res if x[5]>=t_since]
print("\nrelaxed (tau<550 Myr): N=%d median TC/obs=%.2f, chi2/N=%.1f"%(len(rel),np.median([x[3] for x in rel]),np.mean([x[6]**2 for x in rel])))
print("unrelaxed (tau>550):   N=%d median TC/obs=%.2f, chi2/N=%.1f"%(len(unr),np.median([x[3] for x in unr]),np.mean([x[6]**2 for x in unr])))
from scipy.stats import spearmanr
print("Spearman TC/obs vs tau_ph: rho=%.2f p=%.3g"%spearmanr([x[3] for x in res],[x[5] for x in res]))
