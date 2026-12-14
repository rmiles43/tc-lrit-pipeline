"""TC-LRIT II Section 4: today's Milky Way walls with the edge speed V = v_f (1 - e^(-Delta f/T)) = 0.971 v_f (switch) to
0.979 v_f (today) in place of v_f = 825 km/s, at z_T = 0.031 (t = 0.443 Gyr). Check: a second random seed of the quanta
sample, and the analytic time to cross 50 kpc at the edge speed. Also the Milky Way outer-mass fit (zt031_a0.py grid) at
0.971 v_f. Usage: python3 walls_v097.py"""
import os as _os
exec(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'walls_new.py')).read().split('for Mh in')[0])
exec(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'chi_new.py')).read().split('for a0 in')[0].split('G=T.G')[1])
t = 0.443; kms_kpc_Myr = 1.0227
for f in (0.971, 0.979):
    print(f"time to 50 kpc: v_f {50/(825*kms_kpc_Myr/1000):.1f} Myr; {f} v_f {50/(f*825*kms_kpc_Myr/1000):.1f} Myr")
for Mh in (1.0e12, 1.2e12, 1.5e12):
    S = W.build(7e10, Mh, W.cD(Mh))
    a = [wall(S, t, 825.*f, seed=s) for f in (1.0, 0.971, 0.979) for s in (4, 7)]
    print(f"M200={Mh:.1e}: wall today, seed 4 / 7: v_f {a[0]:.1f} / {a[1]:.1f} | 0.971 v_f {a[2]:.1f} / {a[3]:.1f} | 0.979 v_f {a[4]:.1f} / {a[5]:.1f} kpc", flush=True)
AL.setlaw(0.862, 'adopted')
for f in (1.0, 0.971):
    res = []
    for Md in (6.0e10, 6.5e10, 7.0e10):
        pr = ((Md-6.5e10)/0.5e10)**2
        for Mh in (1.0e12, 1.1e12, 1.2e12, 1.35e12, 1.5e12):
            S = W.build(Md, Mh, W.cD(Mh)); M, rw = v1(S, t, 825.*f); r = S['r']
            res.append((W.chi(M, r, pr), Md, Mh, rw))
    b = min(res); print(f"MW fit at {f} v_f: best chi2 = {b[0]:.2f}, Md = {b[1]:.1e}, M200 = {b[2]:.2e}, wall = {b[3]:.0f} kpc", flush=True)
