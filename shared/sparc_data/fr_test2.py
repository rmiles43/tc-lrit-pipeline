import numpy as np, fieldratio as F, sys
from scipy.special import i0,i1,k0,k1
G=F.G
for Md,Rd,lab in [(1e8,1.5,'deep'),(1e9,2.5,'LSB')]:
  for asgas in [0,1]:
    r=np.linspace(0.25,8,24)*Rd; S0=Md/(2*np.pi*Rd**2); y=r/(2*Rd)
    v2=4*np.pi*G*S0*Rd*y**2*(i0(y)*k0(y)-i1(y)*k1(y))
    SB=S0*np.exp(-r/Rd)/1e6/F.Yd
    if asgas: d=np.column_stack([r,np.sqrt(v2),np.ones_like(r),np.sqrt(v2),0*r,0*r,0*r,0*r])
    else: d=np.column_stack([r,np.sqrt(v2),np.ones_like(r),0*r,np.sqrt(v2/F.Yd),0*r,SB,0*r])
    n,r,o,chk,gm=F.build(lab,d,Rd)
    rd,qm,al=o[0.9]; idx=[np.argmin(abs(r-x*Rd)) for x in (1,2.2,4,8)]
    print(lab,'gas' if asgas else 'star','gm/true',np.round(gm[idx]/(v2[idx]/r[idx]),3),'round',np.round(rd[idx]/al[idx],3),'qum',np.round(qm[idx]/al[idx],3))
