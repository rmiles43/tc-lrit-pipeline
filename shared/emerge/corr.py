import numpy as np
from scipy.stats import spearmanr
import jeans as J
out=J.run(2)
d={o[0]:o for o in out if o[1]=='MW'}
G=6.674e-11;Ms=1.989e30;kpc=3.086e19;a0=0.9e-10
rows=[]
for n,o in d.items():
    _,h,dist,L,Re,s,em,ep,sT,sE,sN,ge=o
    gN=G*(L*Ms)/(4/3*Re*kpc)**2   # Upsilon=2 half mass
    t_cross=(4/3*Re*kpc)/(s*1e3)/3.156e13
    rows.append((n,L,Re,dist,sT/s,gN/a0,t_cross,s))
rows=np.array(rows,dtype=object)
r=rows[:,4].astype(float)
for k,lab in [(1,"luminosity"),(2,"R_e"),(3,"distance"),(5,"internal g_N/a0"),(7,"sigma_obs")]:
    rho,p=spearmanr(r,rows[:,k].astype(float)); print("ratio vs %-16s Spearman rho=%+.2f p=%.3f"%(lab,rho,p))
print("max crossing time r12/sigma = %.0f Myr (median %.0f)"%(rows[:,6].astype(float).max(),np.median(rows[:,6].astype(float))))
lmc=["Carina II","Carina III","Horologium I","Hydrus I","Pictor II","Reticulum II"]
peri1=["Bootes I","Bootes III","Carina II","Carina III","Coma Berenices","Horologium I","Pictor II","Segue 1","Willman 1","Sculptor","Sextans"]
for lab,f in [("LMC satellites",lambda n:n in lmc),("non-LMC ultra-faints",lambda n:n not in lmc and d[n][3]<1e5),
              ("pericentre since z_T",lambda n:n in peri1),("no pericentre since z_T (orbit-integrated)",lambda n:n not in peri1 and n in ["Bootes II","Eridanus IV","Hydrus I","Reticulum II","Tucana II","Tucana IV","Tucana V","Ursa Major II","Draco","Ursa Minor","Carina","Crater II","Antlia II","Fornax"])]:
    v=[x[4] for x in rows if f(x[0])]; print("%-42s N=%2d median pred/obs=%.2f"%(lab,len(v),np.median(v)))
# required boost in mass (sigma^4 deep or sigma^2) 
print("median required dynamical-mass boost inside r12 (UFDs): %.1f"%np.median([1/x[4]**2 for x in rows if x[1]<1e5]))
