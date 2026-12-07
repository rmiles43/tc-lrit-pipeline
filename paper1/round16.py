"""Paper I, round 16 (referee items 5, 6, 8): checks behind the revised text (rebuilt 2026-12-06).

(5) The velocity shape as a test independent of Lambda_T.  sigma(v) = 8 pi a^2/(1 + k^2 a^2), k = m v/2, a = 59/m:
    ka = 59 v/(2c) for every m_c, so sigma(v)/sigma(v0) has no free parameter.  Ratios at the data's speeds, checked
    (i) for several m_c (plateau, freeze-out, 60 GeV, washout), and (ii) by Maxwellian averaging over v_rel with the
    two weights used for SIDM halos, <sigma v>/<v> and <sigma v^3>/<v^3>.  Then the present group-to-cluster ratio
    R = (sigma/m)_groups/(sigma/m)_clusters by Monte Carlo (Sagunski groups; Gopika & Desai at face value and with
    30% calibration scatter; against Sagunski clusters and Andrade et al.'s posterior), and, as a check, the
    analytic Gaussian difference for the correlated Sagunski pair.
(6) The ceiling's error: inputs (Omega_c/Omega_b through m_c, sigma ~ m_c^-3), checked by re-solving sigma at
    m_c +/- 1 sigma; lattice inputs at T_D = T_f.  The ceiling forecast with that error: (A) Fisher, (B) Monte Carlo
    (ceiling uncertainty convolved into the exclusion test), (C) scaled published and rebuilt errors.
(8) Appendix B at the adopted scale (O_L, n = 3): see transfer_pheno.out (O_L on the plateau).
"""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from scipy.stats import norm
from scipy.optimize import brentq
import crossover as C
import ceiling_forecast as CF

HBC=0.19733e-13; GEVG=1.783e-24; AM=216/(4*np.pi*(2/np.e)**4)
def sm(m,v): a=AM/m; k=m*(v/3e5)/2; return 8*np.pi*(a*HBC)**2/(1+(k*a)**2)/(m*GEVG)
def maxw(m,vmean,n):
    """<sigma v^n>/<v^n> over a Maxwellian v_rel with mean speed vmean"""
    s=vmean/np.sqrt(8/np.pi); v=np.linspace(1,12*s,6000); f=v**2*np.exp(-v**2/(2*s*s))
    return np.trapezoid(f*v**n*sm(m,v),v)/np.trapezoid(f*v**n,v)
def splitn(rng,c,lo,hi,n):
    z=rng.normal(size=n); return c+np.where(z<0,lo,hi)*z

if __name__=='__main__':
    rng=np.random.default_rng(16)
    print("(5) Velocity shape, sigma(v)/sigma(1460 km/s), cluster cores as reference")
    speeds={'groups, Gopika & Desai (~500)':500,'groups, Sagunski et al. (1150)':1150,'relaxed clusters (1500)':1500,
            'Bullet Cluster (4700)':4700}
    for m in (6.29,6.97,8.45,10.84):
        print(f"  m_c = {m:5.2f} GeV: "+"; ".join(f"{k} {sm(m,v)/sm(m,1460):.4f}" for k,v in speeds.items()))
    for n,lab in ((1,'<sigma v>'),(3,'<sigma v^3>')):
        r=[maxw(6.29,v,n)/maxw(6.29,1460,n) for v in speeds.values()]
        print(f"  Maxwellian {lab}: "+"; ".join(f"{k} {x:.4f}" for k,x in zip(speeds,r)))
    print(f"  groups (1150) / clusters (1500): {sm(6.29,1150)/sm(6.29,1500):.4f}; Bullet / cores: {sm(6.29,4700)/sm(6.29,1460):.3f}")
    N=400000
    gS=rng.normal(0.5,0.2,N); cS=0.19+0.09*(0.5*(gS-0.5)/0.2+np.sqrt(1-0.25)*rng.normal(size=N))  # rho = 0.5
    cA=10**splitn(rng,-1.086,0.138,0.138,N)
    gG=rng.normal(0.146,0.0205,N); gG30=rng.normal(0.146,np.hypot(0.0205,0.3*0.146),N)
    for lab,g,c in (("Sagunski groups / Sagunski clusters",gS,cS),("Sagunski groups / Andrade",gS,cA),
                    ("Gopika (face) / Andrade",gG,cA),("Gopika (30% scatter) / Andrade",gG30,cA)):
        ok=(g>0)&(c>0); R=g[ok]/c[ok]; p=np.mean(R<=1.009)
        print(f"  R = {lab}: median {np.median(R):.2f}, 68% {np.percentile(R,16):.2f}-{np.percentile(R,84):.2f}; "
              f"P(R <= 1.009) = {p:.3f} ({norm.isf(p):.1f} sigma)")
    d=0.5-0.19; s=np.sqrt(0.2**2+0.09**2-2*0.5*0.2*0.09)
    print(f"  check, analytic Sagunski difference: {d:.2f} +/- {s:.3f} ({d/s:.1f} sigma above equality)")

    print("\n(6) The ceiling's error")
    r,mc=C.selfcons(C.P.TF); s0=C.sm(mc); dm=mc*0.064/5.364
    sp,sm_=C.sm(mc-dm),C.sm(mc+dm); print(f"  ceiling {s0:.4f}; inputs: m_c {mc:.3f} +/- {dm:.3f} GeV -> sigma {sm_:.4f}-{sp:.4f} "
          f"(+/- {(sp-sm_)/2:.4f}); scaling 3 dm/m gives +/- {3*dm/mc*s0:.4f}")
    lat=[C.sm(C.selfcons(C.P.TF,**kw)[1]) for kw in C.LATTICE_VARIANTS]
    print(f"  lattice inputs at T_D = T_f: sigma {min(lat):.5f}-{max(lat):.5f}")
    SC=(sp-sm_)/2/s0/np.log(10)
    Z3=CF.Z3
    for true in (0.10,0.12):
        d=np.log10(true/CF.CEIL); V=np.mean(CF.SD**2)+CF.EPS**2
        def need(power):
            zp=norm.ppf(power); f=lambda Nn: d-zp*np.sqrt(V/Nn)-Z3*np.sqrt(V/Nn+SC**2)
            return brentq(f,1,1e6)
        cs=[]
        for s8 in (0.125,0.138):
            for power in (0.5,0.9):
                zp=norm.ppf(power); g=lambda Nn: d-zp*s8*np.sqrt(8/Nn)-Z3*np.sqrt(s8**2*8/Nn+SC**2); cs.append(brentq(g,1,1e6))
        print(f"  true {true}: (A) Fisher with the ceiling's error: N(50%) = {need(0.5):.0f}, N(90%) = {need(0.9):.0f} "
              f"(without: {CF.fisher_N(true):.0f}, {CF.fisher_N(true,0.9):.0f}); (C) published {cs[0]:.0f}/{cs[1]:.0f}, rebuilt {cs[2]:.0f}/{cs[3]:.0f}")
        def excl(m,sd):
            p,mu,var=CF.post(m,sd)
            return np.sum(p*norm.cdf((np.log10(CF.CEIL)-mu)/np.sqrt(var+SC**2)))<0.00135
        grid=[15,20,25,30,35,40,50,60,70,80,90,100,120,140,160,180,200]; pw=[]
        for Nn in grid:
            h=0
            for _ in range(1500):
                sd=rng.choice(CF.SD,Nn); m=np.log10(true)+rng.normal(0,CF.EPS,Nn)+rng.normal(0,sd); h+=excl(m,sd)
            pw.append(h/1500)
        print(f"  true {true}: (B) Monte Carlo N(50%) = {np.interp(0.5,pw,grid):.0f}, N(90%) = {np.interp(0.9,pw,grid):.0f}")
    print(f"  threshold for a perfectly measured value: ceiling + 3 x error = {s0+3*(sp-sm_)/2:.4f}")
