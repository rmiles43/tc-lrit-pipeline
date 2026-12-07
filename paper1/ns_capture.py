"""Neutron-star capture of the 6.33 GeV quanta through the s-Higgs mixing (Paper I, Section 7 'Direct detection').
Two independent capture estimates: (A) closed-form Maxwellian average of the GR-focused geometric rate,
(B) Monte Carlo over a Maxwellian halo with explicit relativistic impact parameter. Both scaled by sigma_N/sigma_sat."""
import numpy as np
GeV2cm2=0.3894e-27; hbarc=1.9733e-14 # GeV cm
m=6.33; mN=0.939; mh=125.1; v=246.2
def sigmaN(theta,ms,lam):
    mu=m*mN/(m+mN); s=theta*mh**2*v/(2*ms**2); yN=0.3*mN/v
    return mu**2/np.pi*(lam*s*yN*theta/(2*m*ms**2))**2*GeV2cm2
for th,ms in ((2e-7,2.0),(1e-6,0.5)):
    print(f"sigma_N(theta={th},m_s={ms}) = {sigmaN(th,ms,0.012):.1e} .. {sigmaN(th,ms,0.020):.1e} cm^2 (lambda_s 0.012..0.020)")
# neutron star: 1.4 Msun, 12 km (as checks_6_12.py), local halo
G=6.674e-8; c=2.998e10; Msun=1.989e33
M=1.4*Msun; R=1.2e6; comp=2*G*M/(R*c**2)
rho=0.3; vbar=270e5 # GeV/cm3 ; 3D velocity dispersion sqrt(<v^2>) (v0=220 km/s -> vbar = sqrt(3/2) v0)
n=rho/m; age=1e10*3.156e7
NN=M/(mN*1.783e-24); sig_sat=np.pi*R**2/NN
vesc2=comp*c**2
# (A) closed form: rate = pi R^2 n <v> (1 + vesc^2 <1/v>/<v>) / (1-comp) ;  Maxwellian <1/v> = sqrt(6/pi)/vbar
v_mean=np.sqrt(8/(3*np.pi))*vbar; inv_v=np.sqrt(6/np.pi)/vbar
CA=np.pi*R**2*n*(v_mean+vesc2*inv_v)/(1-comp)
# (B) Monte Carlo: b_max^2 = R^2/(1-comp) * (1 + vesc^2 /(v^2))  (exact GR for massive particle, v<<c, as in Kouvaris 2008)
rng=np.random.default_rng(1); vv=np.linalg.norm(rng.normal(0,vbar/np.sqrt(3),(2_000_000,3)),axis=1)
CB=np.mean(np.pi*R**2/(1-comp)*(1+vesc2/vv**2)*n*vv)
print(f"compactness 2GM/Rc^2 = {comp:.3f}; sigma_sat = {sig_sat:.1e} cm^2")
print(f"geometric capture rate: (A) {CA:.3e} /s, (B) {CB:.3e} /s, ratio {CB/CA:.4f}")
MPl=1.221e19
N_ch_free=0.633*(MPl/m)**2           # Kaup: M_max = 0.633 M_Pl^2/m
lam=8*np.pi*58.65                    # effective lambda for a.m = 59 (Section 5)
Lam=lam*MPl**2/(4*np.pi*m**2); N_ch_rep=0.22*np.sqrt(Lam)*MPl**2/m**2   # Colpi-Shapiro-Wasserman
print(f"N_Chandrasekhar: non-interacting {N_ch_free:.1e}; with the mean-field repulsion of a.m=59 {N_ch_rep:.1e}")
for th,ms,lab in ((2e-7,2.0,'bottom of window'),(1e-6,0.5,'top of window')):
    for lamS in (0.012,0.020):
        s=sigmaN(th,ms,lamS); f=min(1,s/sig_sat)
        NA=CA*f*age; NB=CB*f*age
        print(f"{lab}, lambda_s={lamS}: sigma_N={s:.1e}, captured in 10 Gyr: (A) {NA:.1e} (B) {NB:.1e}; / N_ch,free = {NA/N_ch_free:.2g}")
# boundary of the window where captured N = N_ch_free (sigma_N needed)
need=N_ch_free/(CA*age)*sig_sat
print(f"sigma_N at which captured N reaches the non-interacting Chandrasekhar number: {need:.1e} cm^2")
# three-body recombination time of the captured gas at the top of the window (thermal radius at T_core = 1e5 K... 1e7 K)
for Tk in (1e5,1e7):
    T=Tk*8.617e-14 # GeV
    rho_c=1e15; mg=m*1.783e-24
    rth=np.sqrt(9*T*1.602e-3/ (4*np.pi*G*rho_c*mg)) # T in erg: GeV->erg 1.602e-3
    Ntop=CA*min(1,sigmaN(1e-6,0.5,0.02)/sig_sat)*age; nd=Ntop/(4/3*np.pi*rth**3)
    a=58.65*hbarc/m; K3=84*(1.0546e-27/mg)*a**4
    print(f"T_NS={Tk:.0e} K: thermal radius {rth:.1e} cm, n={nd:.1e} cm^-3, three-body rate K3 n^2 = {K3*nd**2:.1e} /s, T/E_B = {T/(1/(m*(a/hbarc)**2)):.1e}")
# (C) literature form, Bell, Melatos & Petraki 2013 eq. (15) / McDermott, Yu & Zurek 2012: C = sqrt(6 pi) (rho/m) (1/vbar) 2GMR/(1-2GM/R) f,
#     with the kinematic factor [1-(1-exp(-B^2))/B^2] and Pauli blocking xi = min(1, sqrt(2) mu v_esc / p_F)
mu=m*mN/(m+mN); vesc=np.sqrt(vesc2); B2=vesc2/vbar**2*6*m*mN/(m-mN)**2; kin=1-(1-np.exp(-B2))/B2
xi=min(1,np.sqrt(2)*mu*vesc/c/0.575)
CC=np.sqrt(6*np.pi)*n/vbar*2*G*M*R/(1-comp)*kin*xi
print(f"(C) literature form: {CC:.3e} /s (kinematic factor {kin:.4f}, xi {xi:.2f}); C/A = {CC/CA:.3f}")
print(f"captured at top of window, lambda_s=0.02, method C: {CC*min(1,sigmaN(1e-6,0.5,0.02)/sig_sat)*age:.1e}")
print(f"N_ch non-interacting with coefficient 1 (McDermott et al.): {(MPl/m)**2:.1e}")
# where in the window: theta needed at each m_s for N_capt = N_ch (sigma_N ~ theta^4 / m_s^8)
for ms in (0.5,0.7,1.0,1.5,2.0):
    for lamS in (0.012,0.020):
        th=1e-6*(need/sigmaN(1e-6,ms,lamS))**0.25
        print(f"  m_s={ms} lambda_s={lamS}: N_capt = N_ch,free at theta = {th:.1e}")
