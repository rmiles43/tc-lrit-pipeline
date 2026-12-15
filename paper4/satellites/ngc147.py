"""TC-LRIT II, Section 10 and Appendix C: NGC 147. The pipeline takes M_V = -16.57 and R_e = 1.05 kpc (circularized) from
Crnojevic et al. 2014, whose photometry reaches mu_g ~ 32 and includes the symmetric tidal tails; the dispersion
(16 +- 1 km/s, Geha et al. 2010) is measured on the main body (r_eff ~ 1.75'). Main-body alternatives:
M_V = -14.6 (McConnachie 2012) or -15.46 (Harris et al. 2013); R_e = 623 pc semi-major (McConnachie 2012) or
1.75' (Geha et al. 2010), circularized with e = 0.46. Rotation: v_max = 17 +- 2 km/s (Geha et al. 2010), not reached;
the dispersion is raised to sigma_eff = sqrt(sigma^2 + k v^2), k = 1/3 (lower) or 1/2.
Orbit: pericentre 0.3-0.5 Gyr ago at ~70 kpc (Sohn et al. 2020). Check: Jeans (method A) against Wolf (method B)."""
import os, sys, numpy as np
sys.argv=['x','0','0.0']
s=open('/home/claude/work/pipeline/paper4/satellites/ml_efe.py').read(); s=s[:s.index("def run(")]
exec(s)
D=724.0; e=0.46
cases=(('pipeline (Crnojevic 2014, incl. tails)',-16.57,1.051),('Harris 2013 mag, McConnachie R_e',-15.46,0.623*np.sqrt(1-e)),
       ('McConnachie 2012 mag and R_e',-14.6,0.623*np.sqrt(1-e)),('McConnachie mag, Geha r_eff',-14.6,1.75/60*np.pi/180*D*np.sqrt(1-e)))
def sig(L,Re,gf,U=2.0):
    Mst=U*L; x=np.logspace(-3,3,4000); r=x*Re; rho=(1+x**2)**-2.5; Mr=Mst*x**3/(1+x**2)**1.5
    gN=G*Mr*Ms/(r*kpc)**2; gg=gf(gN); P=ctz((rho*gg)[::-1],-(r*kpc)[::-1],initial=0)[::-1]
    sJ=np.sqrt(np.trapezoid(P*r**2,r)/np.trapezoid(rho*r**2,r))/1e3
    r12=4/3*Re; sW=np.sqrt(np.interp(r12,r,gg)*r12*kpc/3)/1e3
    return sJ,sW
print(f"{'inputs':42s} {'L_V':>8s} {'R_e':>6s} | TC alone / sigma_obs: 16.0  {'17.0(k=1/3)':>11s} {'18.1(k=1/2)':>11s} | Wolf | Newtonian stars")
for lab,MV,Re in cases:
    L=10**(-0.4*(MV-4.83)); sJ,sW=sig(L,Re,J.g_own); sN,_=sig(L,Re,lambda x:x)
    print(f"{lab:42s} {L:8.1e} {Re:6.3f} | {sJ/16:28.2f} {sJ/17.0:11.2f} {sJ/18.1:11.2f} | {sW/16:4.2f} | {sN/16:.2f}")
# Satellite fit with NGC 147 at main-body inputs: its own -2 ln L, both models, 0.6 dex and 0 dex
MODE_SAVE=None
for lab,MV,Re in cases[:3]:
    L=10**(-0.4*(MV-4.83)); g=('NGC 147','M31',106.0,L,Re,16.0,1.0,1.0)
    out=[]
    for MODE_ in ('surv','LCDM'):
        for sgm,A in ((0.0,{'surv':5.6e8,'LCDM':1e9}[MODE_]),(0.6,1e8)):
            globals()['MODE']=MODE_; c,_=stat(A,sgm,[g]); out.append(c)
    print(f"   NGC 147 -2lnL [{lab}]: TC {out[0]:.1f} (0 dex) / {out[1]:.1f} (0.6 dex); ΛCDM {out[2]:.1f} / {out[3]:.1f}")
tcross=4/3*0.46/16*977.8
print(f"Orbit: pericentre 0.3-0.5 Gyr ago; crossing time at r_1/2 (main body) {tcross:.0f} Myr -> {300/tcross:.0f}-{500/tcross:.0f} crossing times since")
