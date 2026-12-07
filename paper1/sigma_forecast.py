"""Paper I, referee item 5: how large a cluster strong-lensing sample decides the scalar realization's sigma/m.
Andrade et al. (2022) infer the cluster-averaged cross-section in log space: log10(sigma/m) = -1.086 +/- 0.125 (8 clusters).
Assume the error scales as N^-1/2 (per-cluster scatter dominated) and the central value stays put."""
import numpy as np
mu_obs,s_obs,N0=-1.086,0.125,8
for lab,pred in (("transfer reading (0.145)",0.145),("coupling-free reading (0.190)",0.190)):
    d=np.log10(pred)-mu_obs
    lin=(pred-0.082)/np.hypot(0.027,0.005)
    print(f"{lab}: log-space tension {d/s_obs:.1f} sigma (linear errors: {lin:.1f} sigma)")
    for k in (3,5): print(f"   clusters needed for {k} sigma: {N0*(s_obs*k/d)**2:.0f}")
# if the truth is 0.145: clusters to detect sigma/m > 0 against a CDM-like floor of 0.01 at 5 sigma
d=np.log10(0.145)-np.log10(0.01); print(f"if sigma/m = 0.145 is true: clusters to separate it from 0.01 at 5 sigma: {N0*(s_obs*5/d)**2:.0f}")
