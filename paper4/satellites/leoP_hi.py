"""TC-LRIT II Section 10 and Appendix C: Leo P's HI rotation (Bernstein-Cooper et al. 2014: V_c = 15 +- 5 km/s at 60 arcsec; gas : stars ~ 2 : 1
inside the HI radius) against the circular speed each model predicts at r = 60" = 0.471 kpc (D = 1.62 Mpc).
Baryons: stars M* = 1.25 x 4.4e5 (Plummer, R_e = 0.15 / 0.25 / 0.34 kpc) plus gas of 1x or 2x the stellar mass inside r, with the
gas spread like the stars. Models at the adopted parameters (ELVES scatter, slope 2.39; TC log A 6.267, LCDM 6.043; fit_noise_R_rot1).
TC: (A) g = g_TC(g_N) of the enclosed baryons, plus surviving closed charge where P12 leaves any (median and 16-84% over the halo
distribution); (B) the deep-MOND asymptote v^4 = G M_b a0 as an upper bound for TC without survivors.
LCDM: v^2 = G [M_b(<r) + M_NFW(<r)] / r over its halo distribution. Usage: python3 leoP_hi.py"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('FIT', 'adopted'); os.environ['NQ'] = '400'
src = open(os.path.join(HERE, 'p12_predictions_fit.py')).read(); src = src[:src.index('print(f"FIT={FIT}')]
sys.argv = ['x']; exec(compile(src, 'p12fit', 'exec'))
D = 1620.0; r0 = 60/3600*np.pi/180*D; Lv_ = Lv(-9.27); Mst = 1.25*Lv_; GK = G*Ms/kpc/1e6   # km^2/s^2 per Msun/kpc
print(f"r = 60 arcsec = {r0:.3f} kpc; M* = {Mst:.2e} Msun")
for fg in (1.0, 2.0):
    for Re in (0.15, 0.25, 0.34):
        x = r0/Re; Mb = (1+fg)*Mst*x**3/(1+x**2)**1.5
        gN = G*Mb*Ms/(r0*kpc)**2; gT = J.g_own(np.array([gN]))[0]
        vT = np.sqrt(gT*r0*kpc)/1e3
        vM = (G*(1+fg)*Mst*Ms*J.a0)**0.25/1e3
        # TC with survivors and LCDM over the halo distributions
        vTs = []; vL = []
        for Mp in masses(Lv_, 1.25, PAR['TC'][0], None):
            c = cDM(Mp); rt = rjac(Mp, c, 1620.0, 'MW')
            r = np.logspace(-3, 3, 4000)*Re; Mr = Mst*(r/Re)**3/(1+(r/Re)**2)**1.5
            gTr = J.g_own(G*Mr*Ms/(r*kpc)**2); Mph = (gTr - G*Mr*Ms/(r*kpc)**2)*(r*kpc)**2/(G*Ms)
            f = max(0.0, 1 - np.interp(rt, r, Mph)/nfw_M(rt, Mp, c))
            vTs.append(np.sqrt(vT**2 + GK*f*nfw_M(min(r0, rt), Mp, c)/r0))
        for Mp in masses(Lv_, 1.25, PAR['LCDM'][0], None):
            c = cDM(Mp); vL.append(np.sqrt(GK*(Mb + nfw_M(r0, Mp, c)/0.843)/r0))
        pT = np.percentile(vTs, [50, 16, 84]); pL = np.percentile(vL, [50, 16, 84])
        print(f"gas/stars {fg:.0f}, R_e {Re:.2f}: M_b(<r) {Mb:.2e} | TC (A) baryons only {vT:5.1f}, with survivors {pT[0]:5.1f} ({pT[1]:.1f}-{pT[2]:.1f}); (B) deep-MOND bound {vM:5.1f} | LCDM {pL[0]:5.1f} ({pL[1]:.1f}-{pL[2]:.1f}) km/s")
print("observed: V_c = 15 +- 5 km/s (Bernstein-Cooper et al. 2014)")
