"""Paper I, Section 7 table ("sigma/m predicted") and Section 6 readings of C2 (updated 2026-12-06 to the plateau).

sigma/m = 8 pi a^2/(1 + k^2 a^2)/m with a*m = 216/(4 pi mu^4), k = m v_rel/2, at each data set's relative velocity,
for the plateau m_c (n_c/n_b = 0.795) and for the readings of C2: decoupling at sphaleron freeze-out, at 60 GeV,
and no transfer (n_c/n_b = 1.03, illustrative). m_c = (Omega_c/Omega_b) m_p/(n_c/n_b).
"""
import numpy as np, os, sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import params as P
e=np.e; hbarc=0.19733e-13; GeVg=1.783e-24
def sm(v,mc=P.MC,mu=2/e):
    a=216/(4*np.pi*mu**4*mc); k=mc*(v/3e5)/2
    return 8*np.pi*(a*hbarc)**2/(1+(k*a)**2)/(mc*GeVg), k*a
DATA=[("Dwarf and LSB cores (Kaplinghat, Tulin & Yu 2016)",50),("Groups, X-ray shapes (Gopika & Desai 2023)",500),
      ("Cluster and galaxy halo shapes (Peter et al. 2013)",1000),("X-COP density profiles (Eckert et al. 2022)",1000),
      ("Galaxy groups, Jeans and lensing (Sagunski et al. 2021)",1150),("Cluster strong lensing (Andrade et al. 2022)",1460),
      ("Relaxed clusters, Jeans and lensing (Sagunski et al. 2021)",1500),("MACS J0138 (O'Donnell et al. 2026), upper speed",2090),
      ("Bullet Cluster (Randall et al. 2008)",4700)]
if __name__=='__main__':
    for lab,v in DATA:
        s,ka=sm(v); print(f"{lab:58s} v_rel = {v:5d} km/s  ka = {ka:.3f}  sigma/m = {s:.4f} cm2/g")
    for lab,r in (("plateau",P.R_NC),("decoupling at sphaleron freeze-out",0.7217),("decoupling at T_D = 60 GeV",0.5955),
                  ("no transfer (illustrative, if unbound)",1.027)):
        mc=P.OC_OB*P.mp/r; print(f"{lab:40s} n_c/n_b = {r:.3f}  m_c = {mc:.2f} GeV  sigma/m(1460) = {sm(1460,mc)[0]:.4f}  M = {mc/P.D0*1e3:.0f} MeV")
