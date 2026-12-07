import numpy as np
from jeans import *
def stats(out,sel):
    zt=[pull(o[8],o[5],o[6],o[7]) for o in out if sel(o)]
    ze=[pull(o[9],o[5],o[6],o[7]) for o in out if sel(o)]
    zt,ze=np.array(zt),np.array(ze)
    return len(zt),(zt**2).sum(),(ze**2).sum(),np.median([o[8]/o[5] for o in out if sel(o)]),np.median([o[9]/o[5] for o in out if sel(o)])
groups={"MW classical (L>1e5)":lambda o:o[1]=='MW' and o[3]>1e5,
        "MW ultra-faint (L<1e5)":lambda o:o[1]=='MW' and o[3]<=1e5,
        "M31":lambda o:o[1]=='M31',
        "All":lambda o:True,
        "All excl. Draco,UMi,CVnI":lambda o:o[0] not in("Draco","Ursa Minor","Canes Venatici I")}
for U in [1,2,3]:
    out=run(U)
    print("Upsilon=%d"%U)
    for g,f in groups.items():
        n,ct,ce,rt,re=stats(out,f)
        print("  %-28s N=%2d chi2 TC=%7.1f EFE=%7.1f  median pred/obs TC=%.2f EFE=%.2f"%(g,n,ct,ce,rt,re))
# best-fit Upsilon per group
Us=np.arange(0.5,8.01,0.25)
cache={U:run(U) for U in Us}
for g,f in groups.items():
    for k,lab in [(8,"TC"),(9,"EFE")]:
        c=[sum(pull(o[k],o[5],o[6],o[7])**2 for o in cache[U] if f(o)) for U in Us]
        i=int(np.argmin(c)); print("best Ups %-28s %-3s = %.2f chi2=%.1f"%(g,lab,Us[i],c[i]))
# timing: own frame condition for MW sats inside r_b
print("\nTiming (v_f=1150 km/s; gap = 4.73 ln(6e10/Mb) Myr):")
out=run(2)
eng=[]
for o in out:
    if o[1]!='MW': continue
    n,h,d,L,Re,s=o[:6]; Mb=2*L
    gap=4.73*np.log(6e10/Mb); tarr=d*0.850
    own = d>144 or tarr>gap
    if not own: eng.append((n,d,gap,tarr,o[10],s,o[6],o[7]))
for e in eng: print("  engulfed: %-16s d=%5.1f gap=%5.1f arr=%5.1f  Newton=%.2f obs=%.2f pull=%+.1f"%(e[0],e[1],e[2],e[3],e[4],e[5],pull(e[4],e[5],e[6],e[7])))
print("  N engulfed =",len(eng))
# Crater II repeated pericentre
print("\nCrater II repeated stripping:")
L=10**(-0.4*(-8.18-4.83)); Re=116.57*np.tan(31.2/60*np.pi/180)
for U in [1,2]:
    M=U*L*Ms; a=Re*kpc
    # find M_conv such that capped Jeans sigma = 2.34: cap modelled as phantom total limited -> approximate by scaling
    # TC phantom inside: use Wolf-like conversion
    sT=sigma_jeans(M,a,g_own)
    from scipy.optimize import brentq
    def sig_cap(Mc):
        # phantom capped: total enclosed effective mass min(TC-equivalent, M*+Mc) with r_b where phantom hits Mc
        x=np.logspace(-3,3,4000); r=x*a; rho=(1+x**2)**-2.5; Mr=M*x**3/(1+x**2)**1.5
        gN=G*Mr/r**2; g=g_own(gN); Mph=g*r**2/G-Mr
        Mph=np.minimum(Mph,Mc*Ms)
        gg=G*(Mr+Mph)/r**2
        P=ctz((rho*gg)[::-1],-r[::-1],initial=0)[::-1]
        return np.sqrt(np.trapezoid(P*r**2,r)/np.trapezoid(rho*r**2,r))/1e3
    Mneed=brentq(lambda Mc:sig_cap(Mc)-2.34,1e3,1e9)
    print("  U=%d uncapped %.2f; M_conv needed for 2.34 km/s: %.2e Msun (1-sigma range %.2e-%.2e)"%(U,sT,Mneed,brentq(lambda Mc:sig_cap(Mc)-2.04,1e3,1e9),brentq(lambda Mc:sig_cap(Mc)-2.76,1e3,1e9)))
for MJ,lab in [(4.2e7,"3e8, rp27"),(6.5e7,"3e8, rp39"),(1.4e8,"1e9, rp27"),(2.2e8,"1e9, rp39")]:
    for f in [0.3,0.5]:
        for N in [3,4]:
            print("  M200 %-10s f=%.1f N=%d -> M_conv=%.1e"%(lab,f,N,MJ*f**(N-1)))
