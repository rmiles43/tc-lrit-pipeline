"""TC-LRIT II, Section 10 and Appendix C: advance predictions of P12 for faint isolated dwarfs with no measured stellar dispersion.
Model as in the corrected comparison (ml_efe.py: slope 2.4, population M*/L, normalisation of the 0.6 dex fit A = 1e8),
halo masses drawn from the 0.6 dex log-normal scatter (Gauss-Hermite, 9 nodes).
Per dwarf: probability that its Jacobi radius about the nearest giant lies inside r_fill (survivors), the expected survivor
fraction, and the predicted line-of-sight dispersion (median and 16-84% over the halo distribution) for TC under P12,
TC alone and Lambda-CDM. Two methods for TC: A = isotropic Jeans (predict(), luminosity-weighted), B = mass inside
4/3 R_e (bounding.py method B, Wolf-type estimator); they were cross-checked in bounding.py and are again here.
Inputs: Tucana B (Sand et al. 2022: M_V -6.9, r_h 80 pc, D = 1.4 Mpc from the Milky Way);
Pegasus W (McQuinn et al. 2023: M_V -7.20, r_h 100 pc, 915 kpc from the Milky Way, 348 kpc from M31);
Leo P (McQuinn et al. 2015: M_V -9.27, D = 1.62 Mpc, M*/L_V = 1.25 from its star formation history; half-light radius
not measured: R_e = 0.15-0.34 kpc, the upper end the radius at which its resolved stars reach the background, Rhode et al. 2013,
0.725 arcmin). Ellipticities are not used.
Usage: python3 p12_predictions.py"""
import os, sys, numpy as np
os.environ.setdefault('TCLRIT_WORK', '/home/claude/work/pipeline/.work')
sys.argv = ['x', '0', '0.6']; os.environ['CORR'] = 'mc'; os.environ['ONLYPOP'] = '1'
src = open('/home/claude/work/pipeline/paper4/satellites/ml_efe.py').read().split('print(f"EFE')[0]
exec(compile(src, 'ml_efe_core', 'exec'))
Bs = open('/home/claude/work/pipeline/paper4/satellites/bounding.py').read()
exec(Bs[Bs.index('def rjac'):Bs.index('def methodB')])
Lv = lambda MV: 10**(-0.4*(MV-4.83))
# name, L_V, R_e (kpc), M*/L_V, nearest giant, distance to it (kpc)
NEW = (('Tucana B', Lv(-6.9), 0.080, 2.0, 'MW', 1400.0),
       ('Pegasus W', Lv(-7.20), 0.100, 2.0, 'M31', 348.0),
       ('Leo P (R_e 0.15)', Lv(-9.27), 0.15, 1.25, 'MW', 1620.0), ('Leo P (R_e 0.25)', Lv(-9.27), 0.25, 1.25, 'MW', 1620.0),
       ('Leo P (R_e 0.34)', Lv(-9.27), 0.34, 1.25, 'MW', 1620.0))
# also re-derive two measured faint dwarfs as a check of the machinery against adopted_dwarfs.py / bounding.py
CHECK = [(n, L, Re, UDIRR.get(n, 2.0), h, d, s) for n, h, d, L, Re, s, em, ep in FLD if n in ('Leo T', 'Eridanus II', 'Tucana', 'Phoenix', 'And XXVIII')]
A = 1e8; SIG = 0.6; ALPHA = 2.4
xh9, wh9 = np.polynomial.hermite_e.hermegauss(9); wh9 = wh9/wh9.sum()
def methodB_U(L, U, Re, rt, Mp, c):
    Mst = U*L; r = np.logspace(-3, 3.5, 20000); Mr = Mst*(r/Re)**3/(1+(r/Re)**2)**1.5; gN = G*Mr*Ms/(r*kpc)**2
    gT = J.g_own(gN); Mcap = (gT-gN)*(r*kpc)**2/(G*Ms); Md = nfw_M(np.minimum(r, rt), Mp, c)
    f = max(0.0, 1-np.interp(rt, r, Mcap)/nfw_M(rt, Mp, c)); r12 = 4/3*Re
    g12 = np.interp(r12, r, gT)+G*f*np.interp(r12, r, Md)*Ms/(r12*kpc)**2
    rfill = np.interp(nfw_M(1e3, Mp, c), Mcap, r)
    return f, np.sqrt(g12*r12*kpc/3)/1e3, rfill
def wq(v, w, q):
    o = np.argsort(v); cw = np.cumsum(w[o]); return np.interp(q, cw, v[o])
def predict_dwarf(n, L, Re, U, h, d):
    UL[n] = U
    m0 = 10+np.log10(U*L/A)/ALPHA; sm = SIG/ALPHA; mu = m0-0.9*np.log(10)*sm**2
    ps = fs = 0.0; sv = {'P12': [], 'TC': [], 'LCDM': [], 'B': []}; rts = []; rfs = []
    for x, w in zip(xh9, wh9):
        Mp = 10**(mu+sm*x); c = cDM(Mp); rt = rjac(Mp, c, d, h)
        f, sB, rf = methodB_U(L, U, Re, rt, Mp, c); ps += w*(f > 0); fs += w*f; rts.append(rt); rfs.append(rf)
        sv['P12'].append(predict(n, h, d, L, Re, Mp, 'surv')); sv['TC'].append(predict(n, h, d, L, Re, Mp, 'TC'))
        sv['LCDM'].append(predict(n, h, d, L, Re, Mp, 'LCDM')); sv['B'].append(sB)
    out = {k: (wq(np.array(v), wh9, 0.5), wq(np.array(v), wh9, 0.16), wq(np.array(v), wh9, 0.84)) for k, v in sv.items()}
    return ps, fs, out, np.median(rts), np.median(rfs)
print(f"Adopted model: slope {ALPHA}, scatter {SIG} dex, A = {A:.0e}; dispersions in km/s, median (16-84%) over the halo distribution")
print(f"{'Galaxy':12s} {'L_V':>8s} {'d_giant':>8s} {'r_J':>6s} {'r_fill':>6s} {'P(surv)':>7s} {'E[f]':>5s} | {'TC, P12 (Jeans)':>18s} {'TC, P12 (4/3 R_e)':>18s} {'TC alone':>8s} {'LCDM':>16s}")
for lab, rows_ in (('advance', NEW), ('check', [(n, L, Re, U, h, d) for n, L, Re, U, h, d, s in CHECK])):
    print(f"-- {lab}")
    for n, L, Re, U, h, d in rows_:
        ps, fs, o, rt, rf = predict_dwarf(n, L, Re, U, h, d)
        f3 = lambda t: f"{t[0]:5.1f} ({t[1]:.1f}-{t[2]:.1f})"
        extra = ''
        if lab == 'check':
            s = [x for x in CHECK if x[0] == n][0][6]; extra = f" | observed {s:.1f}"
        print(f"{n:17s} {L:8.1e} {d:7.0f}k {rt:5.0f}k {rf:5.0f}k {ps:7.2f} {fs:5.2f} | {f3(o['P12']):>18s} {f3(o['B']):>18s} {o['TC'][0]:8.1f} {f3(o['LCDM']):>16s}{extra}", flush=True)
