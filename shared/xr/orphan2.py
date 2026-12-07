import numpy as np
G=4.30091e-6; aD=0.9e-10/(1e6/3.0857e19)
Z=lambda D:1+D+D**6/729; Dg=np.logspace(-6,4,100001); X=Dg-Dg/Z(Dg); law=lambda gN: aD*np.interp(gN/aD,X,Dg)
Mb3=lambda M,Re,r: M*(r/(r+0.551*Re))**2
def Mdyn(M,Re,r): r=np.maximum(r,1e-4); return law(G*Mb3(M,Re,r)/r**2)*r**2/G
def rdom(M,Re,cap=5.36):  # frame-domain radius where phantom reaches cap*M
    r=np.logspace(-1,4,4000); P=Mdyn(M,Re,r)-Mb3(M,Re,r); return np.interp(cap*M,P,r)
def accrete(Mh,Reh,sats,R0=300.,rq=(25.,)):
    """satellites sink from R0 to 0; phantom outside Jacobi radius is orphaned at current R.
    returns orphaned+delivered phantom inside each rq"""
    Rg=np.logspace(np.log10(R0),-1,400); res=np.zeros(len(rq)); dep_tot=0
    for m,Re_s in sats:
        rd=rdom(m,Re_s); rt_prev=rd
        for R in Rg:
            Mhost=Mdyn(Mh,Reh,R)
            # Jacobi radius for satellite with dyn profile: solve r: Msat(r)/r^3 = 3 Mhost/R^3 (point-mass approx)
            rr=np.logspace(-2,np.log10(rd),300); ms=Mdyn(m,Re_s,rr)
            k=np.where(ms/rr**3 >= 3*Mhost/R**3)[0]; rt=rr[k[-1]] if len(k) else rr[0]
            rt=min(rt,rt_prev)
            if rt<rt_prev:
                dP=(Mdyn(m,Re_s,rt_prev)-Mb3(m,Re_s,rt_prev))-(Mdyn(m,Re_s,rt)-Mb3(m,Re_s,rt))
                for i,q in enumerate(rq):
                    if R<q: res[i]+=dP
                dep_tot+=dP; rt_prev=rt
        # remnant phantom inside final rt delivered to centre
        rem=Mdyn(m,Re_s,rt_prev)-Mb3(m,Re_s,rt_prev); res+=rem
    return res
Re_of=lambda M: 4.0*(M/1e11)**0.56
print('GROUP CENTRAL: host M*=2e11 at z_T grows to 4e11 by accretion after z_T (Re_final 8 kpc)')
for lab,sats in [('2 x 1e11 (major)',[(1e11,Re_of(1e11))]*2),('5 x 4e10',[(4e10,Re_of(4e10))]*5),('20 x 1e10',[(1e10,Re_of(1e10))]*20)]:
    exc=accrete(2e11,Re_of(2e11),sats,rq=(25.,40.))
    Mf=4e11; Ref=8.0; base=[Mdyn(Mf,Ref,r) for r in (25.,40.)]
    print('  %-18s extra phantom inside 25 kpc %.1fe11 -> M_obs/M_TC = %.2f ; inside 40 kpc (5Re) %.2f'%(lab,exc[0]/1e11,(base[0]+exc[0])/base[0],(base[1]+exc[1])/base[1]))
print('DISC: host Mb=5e10 (Re-equivalent 4 kpc), accretes 5% in dwarfs after z_T; RAR radii 20, 40 kpc')
for lab,sats in [('1 x 2.5e9',[(2.5e9,1.0)]),('10 x 2.5e8',[(2.5e8,0.5)]*10)]:
    exc=accrete(5e10,4.0,sats,R0=200.,rq=(20.,40.)); Mf=5.25e10
    print('  %-18s M_obs/M_TC at 20 kpc %.3f, 40 kpc %.3f'%(lab,*( (Mdyn(Mf,4.0,r)+e)/Mdyn(Mf,4.0,r) for r,e in zip((20.,40.),exc))))
