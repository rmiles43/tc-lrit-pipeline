import numpy as np
G=4.30091e-6; aD=0.9e-10/(1e6/3.0857e19)
Z=lambda D:1+D+D**6/729; Dg=np.logspace(-6,4,100001); X=Dg-Dg/Z(Dg); law=lambda gN: aD*np.interp(gN/aD,X,Dg)
Mb3=lambda M,Re,r: M*(r/(r+0.551*Re))**2                       # Hernquist, r1/2=1.33Re
Re_of=lambda M: 4.0*(M/1e11)**0.56                             # ETG size-mass (kpc), ~Shen+03 slope
def phantom(M,Re,r): gN=G*Mb3(M,Re,r)/r**2; return law(gN)*r**2/G-Mb3(M,Re,r)
def ratio(Mf,Ref,pieces,r):
    """pieces: list of baryonic masses whose frozen phantom is deposited centred; returns M_obs/M_TC at r"""
    Mobs=Mb3(Mf,Ref,r)+sum(phantom(m,Re_of(m),r) for m in pieces)
    Mtc=Mb3(Mf,Ref,r)+phantom(Mf,Ref,r); return Mobs/Mtc
Mf=4e11; Ref=8.0
print('central M*=4e11, Re=8 kpc. M_obs/M_TC if phantom is frozen and pieces merged after z_T')
print(' f_ex  N_sat  |  r=1Re   r=5Re(40kpc)  r=25kpc   | deep-limit sqrt-sum ratio')
for fex in [0.0,0.3,0.5,0.7,0.85]:
    for N in [1,3,10]:
        if fex==0 and N>1: continue
        pcs=[Mf*(1-fex)]+[Mf*fex/N]*N if fex>0 else [Mf]
        deep=sum(np.sqrt(pcs))/np.sqrt(Mf)
        print(' %.2f  %3d    |  %.2f     %.2f          %.2f      |  %.2f'%(fex,N,ratio(Mf,Ref,pcs,Ref),ratio(Mf,Ref,pcs,5*Ref),ratio(Mf,Ref,pcs,25),deep))
# typical non-central: M=1e11, fex 0.3, N=3
Mn=1e11; Rn=Re_of(Mn); p=[0.7*Mn]+[0.1*Mn]*3
print('non-central M*=1e11, f_ex=0.3 (3 sats): ratio at 5Re %.2f'%ratio(Mn,Rn,p,5*Rn))
