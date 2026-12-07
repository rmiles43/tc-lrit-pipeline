"""Paper I, referee item 4: the complex-scalar realization's self-interaction against each data set.
sigma = 8 pi a^2/(1 + k^2 a^2), a = 216/(4 pi mu^4 m) (GeV^-1), k = m v_rel/2.  Contact (s-wave), isotropic, so the
velocity-independent hard-sphere limits apply directly. Also: how sigma/m moves under the C2 variants of Section 6."""
import numpy as np
from scipy.optimize import brentq
hbarc_cm=0.19733e-13; GeV_g=1.783e-24; e=np.e
def sm(v,mu=2/e,mc=5.03):
    a=216/(4*np.pi*mu**4*mc); k=mc*(v/3e5)/2
    return 8*np.pi*(a*hbarc_cm)**2/(1+(k*a)**2)/(mc*GeV_g), k*a
rows=[("Dwarf cores (preferred value)",50,"~1-2 (preferred)","Kaplinghat, Tulin & Yu 2016; Elbert et al. 2015"),
      ("Galaxy groups, Jeans + lensing",1150,"0.5 +/- 0.2 (measured)","Sagunski et al. 2021"),
      ("Cluster strong lensing, 8 clusters",1458,"< 0.13 (95%)","Andrade et al. 2022"),
      ("Relaxed clusters, Jeans + lensing",1500,"< 0.35 (95%)","Sagunski et al. 2021"),
      ("Cluster and galaxy halo shapes",1000,"~< 1","Peter et al. 2013"),
      ("Bullet Cluster, mass-to-light",4700,"< 0.7 (68%)","Randall et al. 2008"),
      ("72 merging subclusters",3000,"< 0.47 (95%); < ~2 after revision","Harvey et al. 2015; Wittman et al. 2018")]
for name,v,lim,ref in rows:
    s,ka=sm(v); print(f"{name:38s} v_rel={v:5d} km/s  ka={ka:.3f}  sigma/m={s:.3f} cm2/g   data: {lim}  [{ref}]")
print("mu needed for 0.13 at 1458 km/s:", round(brentq(lambda m: sm(1458,mu=m)[0]-0.13,0.5,1.5),4))
# C2 variants (Section 6): charge per baryon today r = n_c/n_b -> m_c = 5.03/r GeV (Omega_c fixed)
for lab,r in (("C2 as stated (n_c = n_b)",1.0),("charge = B at T_f, then sphalerons (28/79)/(12/37)",(28/79)/(12/37)),("charge = B - L",37/12)):
    mc=5.03/r; print(f"{lab:52s} r={r:.3f} m_c={mc:.2f} GeV  sigma/m(1458)={sm(1458,mc=mc)[0]:.3f}  M={617/r:.0f} MeV  T_f={449*r**(-1/3)*0.617/r:.0f} GeV")
