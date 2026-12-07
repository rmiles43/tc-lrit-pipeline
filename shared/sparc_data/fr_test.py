import numpy as np, fieldratio as F
from scipy.special import i0,i1,k0,k1
G=F.G
for Md,Rd,lab in [(1e9,2.5,'LSB'),(1e10,2.0,'int')]:
    r=np.linspace(0.25,6,24)*Rd; S0=Md/(2*np.pi*Rd**2); y=r/(2*Rd)
    v2=4*np.pi*G*S0*Rd*y**2*(i0(y)*k0(y)-i1(y)*k1(y))
    SB=S0*np.exp(-r/Rd)/1e6/F.Yd
    d=np.column_stack([r,np.sqrt(v2)/1,np.ones_like(r),0*r,np.sqrt(v2/F.Yd),0*r,SB,0*r])
    n,r,o,chk,gm=F.build(lab,d,Rd)
    print(lab,'star chk',chk[0])
    for A in [0.9]:
        rd,qm,al=o[A]
        for x in [1,2.2,3,5]:
            i=np.argmin(abs(r-x*Rd)); print('  R=%.1f Rd round/alg %.3f qumond/alg %.3f'%(r[i]/Rd,rd[i]/al[i],qm[i]/al[i]))
