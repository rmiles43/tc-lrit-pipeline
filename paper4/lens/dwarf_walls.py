"""Upper bound on dwarf walls, v_f x (time since the dwarf switch), for lens redshifts below z_T (TC-LRIT IV Section 7).
Dwarf epoch 0.029 (Planck 2018) and about 0.018 / 0.041 at Planck +/-1 sigma in Omega_m. Two estimates of the time: exact
lookback integral and a midpoint formula."""
import numpy as np
from scipy.integrate import quad
H0=67.4; Om=0.315; E=lambda z: np.sqrt(Om*(1+z)**3+1-Om); Hinv=977.8/H0
tl=lambda z: Hinv*quad(lambda x: 1/((1+x)*E(x)),0,z)[0]; vf=825*1.0227
for zT in (0.029,0.018,0.041):
    for zl in (0.005,0.01,0.02):
        if zl>=zT: continue
        t1=tl(zT)-tl(zl); zm=0.5*(zT+zl); t2=Hinv*(zT-zl)/((1+zm)*E(zm))
        print(f"z_T={zT} lens z={zl}: t since switch {t1:.3f} Gyr (midpoint {t2:.3f}); wall bound v_f t = {vf*t1:.0f} kpc ({vf*t2:.0f})")
