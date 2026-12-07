"""Paper I, round 18c (2026-12-07): the residual annihilation signal today (referee item 7, follow-up).
The residual pairs annihilate s-wave through the contact coupling, so the rate today equals the recombination-era rate.
In the self-conjugate convention used by indirect-detection limits (rate density rho^2 <sigma v>/(2 m^2)) the effective
cross-section is <sigma v>_eff = 2 r/(1 + r)^2 <sigma v>, with r = n(Phi*)/n(Phi) (relic_and_s.py).
Check: f_eff <sigma v>_eff/m must reproduce relic_and_s.py's CMB injection numbers (independent route: from r directly).
"""
import params as P
m=P.MC; canon=3e-26; feff=0.5; planck=3.2e-28
cases=((2.5,4.39e-2,4.77e-28),(3.5,1.33e-2,2.14e-28),(5.0,2.38e-3,5.61e-29))
for k,r,cmb_rs in cases:
    sv=k*canon; eff=2*r/(1+r)**2*sv; inj=feff*eff/m
    print(f"sigma v = {k} x canonical: r = {r:.2e}, <sigma v>_eff today = {eff:.2e} cm^3/s "
          f"({eff/canon:.3f} of canonical); f_eff <sigma v>_eff/m = {inj:.2e} (relic_and_s.py: {cmb_rs:.2e}); "
          f"CMB margin {planck/inj:.1f}")
