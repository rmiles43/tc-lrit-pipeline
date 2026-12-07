# Map the plate's small-scale cut-off to warm-dark-matter language: half-mode wavenumber and thermal-relic mass.
exec(open('exact_lat.py').read())
from scipy.optimize import brentq
nu=1.12; Om_dm=Oc
def alpha_of_m(m):  # Viel et al. 2005, Mpc/h
    return 0.049*m**-1.11*(Om_dm/0.25)**0.11*(h/0.7)**1.22
def khm_of_m(m): return (2**(nu/5)-1)**(1/(2*nu))/alpha_of_m(m)
def m_of_khm(k): return np.exp(brentq(lambda lm: np.log(khm_of_m(np.exp(lm))/k), np.log(1e-3), np.log(1e12)))
def khm_plate(s0):
    # first crossing of T = 0.5 (T oscillates beyond the cut-off, so take the first root)
    f=lambda lk: T(np.exp(lk),s0)-0.5
    lks=np.linspace(np.log(1.),np.log(3000.),90); v=[f(x) for x in lks]
    for i in range(len(v)-1):
        if v[i]>0 and v[i+1]<=0: return np.exp(brentq(f,lks[i],lks[i+1],xtol=1e-4))
    return np.nan
print("WDM check: m=5.7 keV -> k_hm=%.1f h/Mpc; m=3.1 keV -> %.1f"%(khm_of_m(5.7),khm_of_m(3.1)))
rows=[]
rows_=None
for s0 in (3e-24,1e-23,3e-23,1e-22,1.3e-22,3e-22,4.2e-22,1e-21,3e-21,1e-20):
    k=khm_plate(s0); m=m_of_khm(k) if k==k else np.nan
    af=make_cs2(s0)[1]
    rows.append((s0,1/af-1,k,m)); print("dD/D0=%.2g z_f=%.3g k_hm=%.3g h/Mpc m_WDM=%.3g keV"%rows[-1])
rows=np.array(rows)
# bound from m_WDM>5.7 keV (Irsic et al. 2024) and >3.1 keV (Villasenor et al. 2023)
for mlim in (5.7,3.1):
    kl=khm_of_m(mlim); g=interp1d(np.log(rows[:,2]),np.log(rows[:,0]))
    s=float(np.exp(g(np.log(kl)))); zf=float(np.exp(interp1d(np.log(rows[:,2]),np.log(rows[:,1]))(np.log(kl))))
    print("m_WDM > %.1f keV  <=>  k_hm > %.1f h/Mpc  <=>  dD/D0 < %.2g today, formation before z = %.2g"%(mlim,kl,s,zf))
# formation model: extrapolate k_hm proportional to z_f (fit to the rows above)
p=np.polyfit(np.log(rows[:,1]),np.log(rows[:,2]),1)
kfm=float(np.exp(np.polyval(p,np.log(3.6e15))))
print("slope dlnk/dlnz_f=%.3f; formation model z_f=3.6e15 -> k_hm ~ %.1e h/Mpc, m_WDM ~ %.1e keV"%(p[0],kfm,m_of_khm(kfm)))
