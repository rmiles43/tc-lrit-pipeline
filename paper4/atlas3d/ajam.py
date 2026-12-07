"""Axisymmetric JAM (cylindrically aligned, Cappellari 2008) with an algebraic
modified-gravity law  g = F(|g_N|) along g_N.  MGE photometry, own inclination
and beta_z.  Data: SAURON Vrms folded into radius x angle sectors."""
import os as _os
def _tclrit_repo(p=_os.path.dirname(_os.path.abspath(globals().get('__file__', _os.path.join(_os.getcwd(), 'x'))))):
    while p != _os.path.dirname(p) and not _os.path.exists(_os.path.join(p, 'MANIFEST.md')): p = _os.path.dirname(p)
    return p
WORK = _os.environ.get('TCLRIT_WORK') or _os.path.join(_tclrit_repo(), '.work')   # see setup_paths.sh
import numpy as np, glob, warnings
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize_scalar
import fitsr, jam
warnings.filterwarnings('ignore')
G = 4.30091e-3; aD = jam.aD
A = {l.split()[0]: l.split()[1:] for l in open(WORK+'/a3d/aniso.txt') if not l.startswith('#') and l.strip()}

def load(name, nr=8, nang=4, rmin=2.5):
    m = np.loadtxt(jam.MROOT + 'mge_%s.txt' % name, skiprows=1, ndmin=2)
    I, s, qo = m[:, 0], m[:, 1], m[:, 2]
    inc = float(A[name][0]); bz = float(A[name][1])
    ci = np.cos(np.radians(inc)); si = np.sin(np.radians(inc))
    qo = np.maximum(qo, ci + 0.02)                       # deprojectable
    qi = np.sqrt(np.maximum(qo**2 - ci**2, 1e-4)) / si
    pc = float(jam.P1[name][0]) * 1e6 / 206265.0
    sp = s * pc; L = 2 * np.pi * I * sp**2 * qo
    f = glob.glob(jam.KROOT + '*/PXF_bin_MS_%s_r*_idl.fits.gz' % name)[0]
    h, d, _ = fitsr.hdus(f)[1]; t = fitsr.table(h, d)
    x, y, F, B = [t[k].astype(float) for k in ['XS', 'YS', 'FLUX', 'BINSIZE']]
    w = F * B; k = np.hypot(x, y) < 12
    pa = 0.5 * np.arctan2(2 * np.sum(w[k] * x[k] * y[k]), np.sum(w[k] * x[k]**2) - np.sum(w[k] * y[k]**2))
    xp = x * np.cos(pa) + y * np.sin(pa); yp = -x * np.sin(pa) + y * np.cos(pa)
    V = t['VPXF'].astype(float); S = t['SPXF'].astype(float)
    r0 = np.hypot(xp, yp); V = V - np.median(V[r0 < 3]) if (r0 < 3).any() else V - np.median(V)
    Vr = np.sqrt(V**2 + S**2)
    ok = np.isfinite(Vr) & (r0 > rmin) & (S > 0)
    ax, ay, Vr = np.abs(xp[ok]), np.abs(yp[ok]), Vr[ok]
    rr = np.hypot(ax, ay); th = np.arctan2(ay, ax)
    re = np.logspace(np.log10(rmin), np.log10(rr.max() * 1.0001), nr + 1)
    te = np.linspace(0, np.pi / 2 + 1e-9, nang + 1)
    X, Y, Vb, Eb = [], [], [], []
    for a, b in zip(re[:-1], re[1:]):
        for c, e in zip(te[:-1], te[1:]):
            kk = (rr >= a) & (rr < b) & (th >= c) & (th < e)
            if kk.sum() < 3: continue
            X.append(np.median(ax[kk])); Y.append(np.median(ay[kk])); v = np.median(Vr[kk]); Vb.append(v)
            rs = 1.4826 * np.median(np.abs(Vr[kk] - v))
            Eb.append(np.hypot(rs / np.sqrt(kk.sum()), 0.03 * v))
    return dict(name=name, inc=inc, bz=bz, ci=ci, si=si, sp=sp, qi=qi, L=L, pc=pc,
                X=np.array(X) * pc, Y=np.array(Y) * pc, Vb=np.array(Vb), Eb=np.array(Eb), pa=np.degrees(pa))

def setup(g, nR=90, nu=48):
    sp, qi, L = g['sp'], g['qi'], g['L']
    rmax = sp.max() * 12; rmin = sp.min() / 20
    Rg = np.concatenate([[0], np.logspace(np.log10(rmin), np.log10(rmax), nR)])
    zg = Rg.copy()
    R2, Z2 = np.meshgrid(Rg, zg, indexing='ij')
    rho = np.zeros_like(R2)
    for Lj, s, q in zip(L, sp, qi):
        rho += Lj / ((2 * np.pi)**1.5 * s**3 * q) * np.exp(-(R2**2 + Z2**2 / q**2) / (2 * s**2))
    # Newtonian field per unit M/L (Cappellari 2002 eqs), Gauss-Legendre in u
    u, wu = np.polynomial.legendre.leggauss(nu); u = 0.5 * (u + 1); wu = 0.5 * wu
    gR = np.zeros_like(R2); gz = np.zeros_like(R2)
    for Lj, s, q in zip(L, sp, qi):
        e2 = 1 - q**2
        for uk, wk in zip(u, wu):
            den = 1 - e2 * uk**2
            ex = np.exp(-uk**2 / (2 * s**2) * (R2**2 + Z2**2 / den)) / np.sqrt(den)
            c = np.sqrt(2 / np.pi) * G * Lj / s**3 * uk**2 * wk
            gR += c * R2 * ex; gz += c * Z2 * ex / den
    g['grid'] = (Rg, zg, rho, gR, gz)
    # LOS sampling for each data point
    smax = rmax; sg = np.concatenate([-np.logspace(np.log10(smax), np.log10(rmin), 120), [0], np.logspace(np.log10(rmin), np.log10(smax), 120)])
    xp = g['X'][:, None]; yp = g['Y'][:, None]; s_ = sg[None, :]
    xx = xp + 0 * s_; yy = -yp * g['ci'] + s_ * g['si']; zz = yp * g['si'] + s_ * g['ci']
    RR = np.hypot(xx, yy)
    g['los'] = (sg, RR, np.abs(zz), (xx / np.maximum(RR, 1e-9))**2, (yy / np.maximum(RR, 1e-9))**2)
    return g

def model(g, ups, law):
    Rg, zg, rho, gR0, gz0 = g['grid']
    gN = ups * np.hypot(gR0, gz0); fac = np.where(gN > 0, law(np.maximum(gN, 1e-30)) / np.maximum(gN, 1e-30), 1.0)
    gR = ups * gR0 * fac; gz = ups * gz0 * fac
    # nu sigma_z^2 = int_z^inf rho g_z dz
    f = rho * gz
    cum = np.concatenate([np.zeros((len(Rg), 1)), np.cumsum(0.5 * (f[:, 1:] + f[:, :-1]) * np.diff(zg)[None, :], 1)], 1)
    Pz = cum[:, -1:] - cum
    b = 1 / (1 - g['bz'])
    dPdR = np.gradient(Pz, Rg, axis=0)
    Pphi = np.maximum(b * (Rg[:, None] * dPdR + Pz) + Rg[:, None] * rho * gR, 0)   # nu <v_phi^2>
    ip_z = RegularGridInterpolator((Rg, zg), Pz, bounds_error=False, fill_value=0)
    ip_p = RegularGridInterpolator((Rg, zg), Pphi, bounds_error=False, fill_value=0)
    ip_r = RegularGridInterpolator((Rg, zg), rho, bounds_error=False, fill_value=0)
    sg, RR, ZZ, cx2, cy2 = g['los']
    pts = np.stack([RR.ravel(), ZZ.ravel()], 1)
    pz = ip_z(pts).reshape(RR.shape); pp = ip_p(pts).reshape(RR.shape); rr = ip_r(pts).reshape(RR.shape)
    si2, ci2 = g['si']**2, g['ci']**2
    m2 = (b * pz * cy2 + pp * cx2) * si2 + pz * ci2
    num = np.trapezoid(m2, sg, axis=1); den = np.trapezoid(rr, sg, axis=1)
    return np.sqrt(np.maximum(num / den, 0))

def fit(g, law):
    def chi(lu):
        return np.sum(((model(g, 10**lu, law) - g['Vb']) / g['Eb'])**2)
    r = minimize_scalar(chi, bounds=(-1.0, 1.7), method='bounded', options={'xatol': 2e-3})
    return r.fun, r.x

def add_bh(g, Mbh):
    """add a central point mass (not scaled by M/L) to the Newtonian field; stored separately"""
    Rg, zg, rho, gR, gz = g['grid']
    R2, Z2 = np.meshgrid(Rg, zg, indexing='ij'); r3 = np.maximum(np.hypot(R2, Z2), 1e-3)**3
    g['bh'] = (G * Mbh * R2 / r3, G * Mbh * Z2 / r3)
    return g
_model0 = model
def model(g, ups, law):
    if 'bh' not in g: return _model0(g, ups, law)
    Rg, zg, rho, gR0, gz0 = g['grid']; bR, bzz = g['bh']
    g2 = dict(g); g2['grid'] = (Rg, zg, rho, gR0 + bR / ups, gz0 + bzz / ups); g2.pop('bh')
    return _model0(g2, ups, law)
