"""Covariant checks of the conversion sector (TC-LRIT II, Appendix C.3; referee point A3).

The field equations are Einstein's, G_mu^nu = 8 pi G (T_m + T_d + T_phi + T_ph)_mu^nu, with every sector minimally coupled
and containing at most first derivatives of its fields and no derivatives of the metric (Appendix C.4; TC-LRIT I).

1. Tensor modes. For g = a^2[(1+h) dx^2 + (1-h) dy^2 + dz^2] - dt^2, any source whose stress is isotropic
   (T^i_j = P delta^i_j: P(X) with phi = phi(t), dust, the quanta at linear order, the phantom with its multiplier
   pressure) has delta T^x_x - delta T^y_y = 0, so the tensor equation is purely geometric:
       delta G^x_x - delta G^y_y = +(h'' + 3 H h' - lap h / a^2) = 0   ->   c_T = 1, no mass term.
   Method 1: that analytic expression. Method 2: the full Einstein tensor of the perturbed metric by finite
   differences (Christoffels and Riemann numerically), on de Sitter and matter-era backgrounds, at several (k, omega).
2. Anisotropic stress that could change c_T: bounded by the phantom's support stress (Appendix C.4).
3. PPN. The metric sector is GR, so gamma = beta = 1 and xi = alpha_1,2,3 = zeta_1..4 = 0; the extra components act only
   as matter in the solar system. Their local density and its effects are computed and compared with ephemeris and PPN bounds.
Run: python3 paper2/covariant/tensor_ppn.py
"""
import numpy as np

# ---------------- 1. tensor modes: numerical Einstein tensor ----------------
def metric(X, a, h):
    t, x, y, z = X
    A = a(t)**2; hv = h(t, z)
    return np.diag([-1.0, A*(1 + hv), A*(1 - hv), A])

def christoffel(X, a, h, d=1e-3):
    g = metric(X, a, h); gi = np.linalg.inv(g)
    dg = np.zeros((4, 4, 4))                      # dg[c, a, b] = d_c g_ab, 4th-order central differences
    for c in range(4):
        e = np.zeros(4); e[c] = d
        dg[c] = (-metric(X + 2*e, a, h) + 8*metric(X + e, a, h) - 8*metric(X - e, a, h) + metric(X - 2*e, a, h))/(12*d)
    G = np.zeros((4, 4, 4))
    for i in range(4):
        G[i] = 0.5*sum(gi[i, dd]*(dg[:, dd, :] + dg[:, :, dd].T - dg[dd, :, :]) for dd in range(4))
    return G                                       # G[i, b, c] = Gamma^i_{bc}

def ricci(X, a, h, d=1e-3):
    Gm = christoffel(X, a, h, d)
    dG = np.zeros((4, 4, 4, 4))                   # dG[e, i, b, c] = d_e Gamma^i_bc
    for e_ in range(4):
        e = np.zeros(4); e[e_] = d
        dG[e_] = (-christoffel(X + 2*e, a, h, d) + 8*christoffel(X + e, a, h, d) - 8*christoffel(X - e, a, h, d) + christoffel(X - 2*e, a, h, d))/(12*d)
    R = np.zeros((4, 4))
    for b in range(4):
        for c in range(4):
            R[b, c] = (sum(dG[i, i, b, c] for i in range(4)) - sum(dG[c, i, b, i] for i in range(4))
                       + sum(Gm[i, i, e]*Gm[e, b, c] for i in range(4) for e in range(4))
                       - sum(Gm[i, c, e]*Gm[e, b, i] for i in range(4) for e in range(4)))
    return R

def einstein_mixed(X, a, h):
    g = metric(X, a, h); gi = np.linalg.inv(g); R = ricci(X, a, h)
    Rs = np.einsum('ab,ab', gi, R); return gi @ R - 0.5*Rs*np.eye(4)

def check_tensor():
    print("1. Tensor modes: delta G^x_x - delta G^y_y, numerical Einstein tensor vs +(h'' + 3H h' + k^2 h/a^2)")
    eps = 1e-4; X = np.array([1.0, 0.1, 0.2, 0.3])
    for lab, a, Hf in (('de Sitter, H = 0.4', lambda t: np.exp(0.4*t), lambda t: 0.4),
                       ('matter era, a ~ t^(2/3)', lambda t: t**(2/3), lambda t: 2/(3*t))):
        for k, w in ((2.0, 1.3), (3.0, 3.0/np.exp(0.4) if 'Sitter' in lab else 3.0), (5.0, 0.7)):
            h = lambda t, z: eps*np.cos(k*z - w*t)
            G1 = einstein_mixed(X, a, h); G0 = einstein_mixed(X, a, lambda t, z: 0.0)
            num = ((G1[1, 1] - G0[1, 1]) - (G1[2, 2] - G0[2, 2]))/eps
            t, z = X[0], X[3]; ph = k*z - w*t
            hdd = -w**2*np.cos(ph); hd = w*np.sin(ph); hh = np.cos(ph)
            ana = +(hdd + 3*Hf(t)*hd + k**2*hh/a(t)**2)
            print(f"   {lab:26s} k={k:.1f} omega={w:.3f}: numerical {num:+.6f}, analytic {ana:+.6f}, difference {num-ana:+.1e}")
    print("   The equation is h'' + 3H h' - lap h/a^2 = 0 for every isotropic-stress source: c_T = 1 exactly, no graviton mass.")

# ---------------- 2. anisotropic stress bound ----------------
G = 6.674e-11; c = 2.998e8; Msun = 1.989e30; pc = 3.086e16; kpc = 1e3*pc; AU = 1.496e11
def gw_bound():
    rho_c = 1.0*Msun/pc**3                       # generous phantom density in a galactic centre
    mu = 2.3e-6*rho_c*c**2                       # shear modulus bounded by the support stress P_ph/(rho c^2) <= 2.3e-6
    m2 = 16*np.pi*G*mu/c**2                      # effective graviton mass^2 of an elastic medium, s^-2
    w = 2*np.pi*100.0
    print(f"\n2. Anisotropic stress: even if the phantom's support stress (P/rho c^2 <= 2.3e-6) acted as a shear modulus at\n"
          f"   1 Msun/pc^3, the tensor mass would be m^2 = {m2:.1e} s^-2 and |c_T - 1| = m^2/2omega^2 = {m2/(2*w**2):.1e} at 100 Hz,\n"
          f"   against GW170817's -3e-15 < c_T - 1 < 7e-16 (and only inside galaxies).")

# ---------------- 3. PPN: local phantom and its effects ----------------
a0_vals = (1.0e-10, 1.2e-10)
Z = lambda D: 1 + D + D**6/729; Q = lambda D: 1 - 1/Z(D)
Dg = np.logspace(-8, 6, 60001); Xg = Q(Dg)*Dg
def Dof(x): return np.exp(np.interp(np.log(x), np.log(Xg), np.log(Dg)))
def Mb_enc(r_kpc):                               # Milky Way baryons, sphericalised: bulge + stellar disc + gas disc
    def expdisc(M, Rd): x = r_kpc/Rd; return M*(1 - (1 + x)*np.exp(-x))
    return 0.9e10*r_kpc**2/(r_kpc + 0.5)**2 + expdisc(4.5e10, 2.6) + expdisc(1.0e10, 7.0)
def rho_phantom(r_kpc, a0, cap=None):
    r = np.array([r_kpc*0.99, r_kpc, r_kpc*1.01])*kpc
    gN = G*Mb_enc(r/kpc)*Msun/r**2; D = Dof(gN/a0)
    s = D*(1 - Q(D)) if cap is None else np.minimum(D*(1 - Q(D)), cap)
    y = r**2*a0*s; return np.gradient(y, r)[1]/(4*np.pi*G*r[1]**2)
def ppn():
    R0 = 8.2
    print("\n3. PPN. Metric sector = GR: gamma = beta = 1, xi = alpha_1,2,3 = zeta_1..4 = 0. Extra components act as matter.")
    rhos = []
    for a0 in a0_vals:
        r1 = rho_phantom(R0, a0); r2 = 2*a0*0.8/(4*np.pi*G*R0*kpc)
        rhos += [r1, r2]
        print(f"   phantom density at R0 = {R0} kpc, a0 = {a0:.1e}: single-triangle law {r1/(Msun/pc**3):.4f} Msun/pc^3, "
              f"plateau s_m = 0.8 {r2/(Msun/pc**3):.4f} Msun/pc^3")
    rho = max(rhos); rho_dm = 0.010*Msun/pc**3
    print(f"   cross-check: the phantom replaces the local dark matter, measured at 0.008-0.013 Msun/pc^3; adopted bound {rho/(Msun/pc**3):.3f}")
    rho_g = rho*1e-3                            # g/cm^3
    print(f"   = {rho_g:.1e} g/cm^3; ephemeris bounds (Pitjev & Pitjeva 2013): < 1.4e-20 (Mars), < 1.1e-20 (Saturn): margin {1.1e-20/rho_g:.0e}")
    for name, aAU, e, sig in (('Mars', 1.524, 0.0934, 5e-4), ('Saturn', 9.537, 0.0565, None)):
        a = aAU*AU; P = 2*np.pi*np.sqrt(a**3/(G*Msun)); dphi = -4*np.pi**2*rho*a**3*np.sqrt(1 - e**2)/Msun   # rad per revolution
        per_cy = dphi*(100*3.156e7/P)*206265.0
        m_in = 4/3*np.pi*a**3*rho/Msun
        print(f"   {name:6s}: perihelion shift {per_cy:+.1e} arcsec/century" + (f" (EPM error {sig:.0e})" if sig else "") +
              f"; phantom mass inside the orbit {m_in:.1e} Msun")
    w = 240e3; a = 9.537*AU; m_in = 4/3*np.pi*a**3*rho/Msun
    print(f"   preferred-frame terms: the phantom rests in the Galaxy's frame and the Sun moves through it at ~240 km/s; a moving\n"
          f"   background enters g_0i in proportion to its enclosed mass, so the effective alpha_1, alpha_2 are of order\n"
          f"   M_ph(<a)/M_sun = {m_in:.0e} at Saturn, against |alpha_1| < 1e-4 and |alpha_2| < 4e-7 (solar system; 1.6e-9 pulsars)")
    Mb8 = Mb_enc(R0)
    print(f"   no external-field or fifth-force term: the capacity is set by the sphere-averaged field about the Galaxy's centre;\n"
          f"   the Sun changes that average by M_sun/M_b(<R0) = {1/Mb8:.0e}, and the centre's reaction acceleration is the same\n"
          f"   for every body (Appendix C.1), so it cancels in solar-system orbits")
    print("   closed-phase quanta: none survive in the Milky Way (Section 5), and the condensate has zero background energy at its\n"
          "   attractor, P(X0) = 0 and P_X(X0) = 0 (TC-LRIT I); with c1 = 0 its mixing with gravity is ordinary Jeans clustering (TC-LRIT I, App. D)")

if __name__ == "__main__":
    check_tensor(); gw_bound(); ppn()

# ---------------- second method for the perihelion shift: direct orbit integration ----------------
def perihelion_check():
    """Integrate an orbit in GM/r^2 plus a uniform background density (force -4 pi G rho r / 3) and measure the
    perihelion advance per revolution, against the formula -4 pi^2 rho a^3 sqrt(1-e^2)/M used above."""
    from scipy.integrate import solve_ivp
    GM = 1.0; a = 1.0; e = 0.3
    for eps in (1e-4, 3e-4):                       # rho a^3 / M, chosen so the advance is measurable numerically
        rho = eps*GM/a**3                          # G = 1 units: force/r = 4 pi rho/3
        rp = a*(1 - e); vp = np.sqrt(GM*(1 + e)/(a*(1 - e)))
        f = lambda t, y: [y[2], y[3], *(-GM*np.array(y[:2])/np.hypot(*y[:2])**3 - 4*np.pi*rho/3*np.array(y[:2]))]
        T = 2*np.pi; sol = solve_ivp(f, (0, 3.2*T), [rp, 0, 0, vp], rtol=1e-12, atol=1e-14, dense_output=True)
        tt = np.linspace(0, 3.2*T, 400001); x, y = sol.sol(tt)[:2]; r = np.hypot(x, y)
        mins = [i for i in range(1, len(r) - 1) if r[i] < r[i-1] and r[i] < r[i+1]]
        ang = np.unwrap(np.arctan2(y[mins], x[mins])); adv = np.mean(np.diff(np.concatenate([[0.0], ang])))
        print(f"   orbit integration, rho a^3/M = {eps:.0e}, e = {e}: advance {adv:+.4e} rad/rev; formula {-4*np.pi**2*eps*np.sqrt(1-e**2):+.4e}")
if __name__ == "__main__":
    print("\n4. Second method for the perihelion formula:"); perihelion_check()
