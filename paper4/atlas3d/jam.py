import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, glob, sys, warnings
from scipy.optimize import minimize_scalar
from scipy.special import erf
import fitsr
warnings.filterwarnings('ignore')
G = 4.30091e-3                       # pc (km/s)^2 / Msun
aD = 0.90e-10 / (1e6 / 3.0857e16)    # a_D in (km/s)^2/pc  (= 2.777)
Zf = lambda D: 1 + D + D**6 / 729
Dst = (729 / 5) ** (1 / 6); S1 = 0.65665
Dg = np.logspace(-6, 5, 120001)

def make_law(kind, L=None, slope=0.9):
    if kind == 'N':
        return lambda gN: gN
    if kind == 'TC':
        s = Dg / Zf(Dg)
    else:
        sp = np.where(Dg > Dst, np.minimum(S1 + slope * (Dg - Dst), L) if L > S1 else L, Dg / Zf(Dg))
        s = sp
    X = Dg - s
    return lambda gN: aD * np.interp(gN / aD, X, Dg)

P1 = {l.split()[0]: l.split()[1:] for l in open(WORK+'/a3d/p1.txt')}
P20 = {l.split()[0]: l.split()[1:] for l in open(WORK+'/a3d/p20.txt')}
KROOT = WORK+'/a3d_raw/atlas3d_stellar_kinematics/'
MROOT = WORK+'/mge_raw/mge_parameters_atlas3d/'

def load(name):
    m = np.loadtxt(MROOT + 'mge_%s.txt' % name, skiprows=1, ndmin=2)
    I, sig, q = m[:, 0], m[:, 1], m[:, 2]
    Dmpc = float(P1[name][0]); pc = Dmpc * 1e6 / 206265.0
    sc = sig * np.sqrt(q) * pc                     # circularised sigma, pc
    Lj = 2 * np.pi * I * sc**2                     # Lsun (r-band)
    f = glob.glob(KROOT + '*/PXF_bin_MS_%s_r*_idl.fits.gz' % name)
    h, d, _ = fitsr.hdus(f[0])[1]; t = fitsr.table(h, d)
    R = np.hypot(t['XS'], t['YS']).astype(float)
    V = t['VPXF'].astype(float); S = t['SPXF'].astype(float)
    V = V - np.median(V[R < 2.5]) if (R < 2.5).any() else V - np.median(V)
    Vrms = np.sqrt(V**2 + S**2)
    eV = np.sqrt((V * t['EVPXF'])**2 + (S * t['ESPXF'])**2) / np.maximum(Vrms, 1)
    ok = np.isfinite(Vrms) & (R > 2.5) & (S > 0)
    R, Vrms, eV = R[ok], Vrms[ok], eV[ok]
    # annuli
    edges = np.logspace(np.log10(2.5), np.log10(R.max() * 1.0001), 9)
    rb, vb, eb = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        k = (R >= a) & (R < b)
        if k.sum() < 4: continue
        rb.append(np.median(R[k])); vb.append(np.median(Vrms[k]))
        rs = 1.4826 * np.median(np.abs(Vrms[k] - np.median(Vrms[k])))
        eb.append(np.hypot(rs / np.sqrt(k.sum()), 0.03 * np.median(Vrms[k])))
    return dict(name=name, pc=pc, sc=sc, Lj=Lj, Rb=np.array(rb) * pc, Vb=np.array(vb), Eb=np.array(eb),
                Re=10**float(P1[name][3]) * pc, Ltot=Lj.sum())

def model_vrms(gal, ups, law, beta=0.0):
    sc, Lj = gal['sc'], gal['Lj']
    r = np.logspace(np.log10(sc.min() / 30), np.log10(sc.max() * 30), 500)
    x = r[:, None] / sc[None, :]
    rho = (Lj / ((2 * np.pi)**1.5 * sc**3))[None, :] * np.exp(-x**2 / 2)
    rho = rho.sum(1)
    Menc = (Lj[None, :] * (erf(x / np.sqrt(2)) - np.sqrt(2 / np.pi) * x * np.exp(-x**2 / 2))).sum(1)
    gN = G * ups * Menc / r**2
    g = law(gN)
    # constant-beta Jeans: d(rho s_r^2 r^{2b})/dr = -rho g r^{2b}
    lr = np.log(r); integrand = rho * g * r**(2 * beta) * r     # d/dlnr
    cum = np.concatenate([[0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(lr))])
    P = (cum[-1] - cum) / r**(2 * beta)                         # rho sigma_r^2 (mass-weighted by luminosity density)
    # projection: Sigma*Vrms^2(R) = 2 int_R^inf (1 - beta R^2/r^2) P r dr / sqrt(r^2-R^2)
    Sig = (Lj[None, :] / (2 * np.pi * sc**2)[None, :] * np.exp(-(gal['Rb'][:, None] / sc[None, :])**2 / 2)).sum(1)
    out = []
    for Ri, Si in zip(gal['Rb'], Sig):
        u = np.linspace(0, np.sqrt(r[-1] - Ri), 400)[1:]   # r = Ri + u^2
        rr = Ri + u**2; Pi = np.interp(rr, r, P)
        f = (1 - beta * Ri**2 / rr**2) * Pi * rr / np.sqrt(rr + Ri) * 2   # dr/sqrt(r-R) = 2 du
        out.append(2 * np.trapezoid(f, u) / Si)
    return np.sqrt(np.maximum(out, 0))

def fit(gal, law, beta=0.0):
    def chi(lu):
        m = model_vrms(gal, 10**lu, law, beta)
        return np.sum(((m - gal['Vb']) / gal['Eb'])**2)
    r = minimize_scalar(chi, bounds=(-1.5, 1.8), method='bounded', options={'xatol': 1e-4})
    return r.fun, r.x

def chi_fixed(gal, law, lu, beta=0.0):
    m = model_vrms(gal, 10**lu, law, beta)
    return np.sum(((m - gal['Vb']) / gal['Eb'])**2), np.median(m / gal['Vb'])
