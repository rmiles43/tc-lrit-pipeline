"""Paper I, round 19c part 2: r_inf on a grid of sigma v with method 3 of rinf_check.py (s number fixed after its
chemical freeze-out), for m_s = 0.5, 1, 2 GeV, run as one process per m_s; the smallest sigma v meeting the CMB bound by
interpolation in ln(margin). Usage: python3 rinf_scan.py <m_s>  (writes rinf_scan_<m_s>.out)."""
import numpy as np, sys, os, time, signal
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import rinf_check as RC, kd_relic as R, relic_and_s as RS
ms=float(sys.argv[1]); t0=time.time()
fn=os.path.join(HERE,f'td3_{ms}.npy')
if os.path.exists(fn):              # map saved by an earlier run; check it against its two defining equations
    Tg,td3=np.load(fn); res=[]
    for i in range(0,len(Tg),10):
        if Tg[i]<RC.FS[ms][0] and Tg[i]>5e-3:
            T=Tg[i]; tn=RC.FS[ms][1]*R.sSM(T); ts=3/106.75*R.sSM(T)
            from scipy.optimize import brentq
            mu=brentq(lambda u: np.log(RC.s_thermo(td3[i],ms,u)[0]/tn),-50*ms,ms*(1-1e-12))
            n,ss=RC.s_thermo(td3[i],ms,mu); res.append(abs(np.log((ss+RC.phi_entropy(td3[i]))/ts)))
    spot=f"saved map; entropy-equation residual at fixed s number, max over T > 5 MeV: {max(res):.0e}"
else:
    Tg=np.exp(np.linspace(np.log(RC.m/5),np.log(1e-3),120)); td3=[]; guess=None
    for T in Tg:
        if T>=RC.FS[ms][0]: td3.append(R.Tdark(T,ms)); continue
        if guess is None: guess=[np.log(R.Tdark(T,ms)),np.log(0.5)]
        Td,mu,x=RC.Td3(T,ms,guess); guess=x; td3.append(Td)
    td3=np.array(td3); np.save(fn,np.array([Tg,td3])); spot="map built"
td2=[]; Tg2=Tg[::3]                 # method 2 only as a bracket: every third grid point
for T in Tg2:
    try: td2.append(R.Tdark(T,ms))
    except ValueError: td2.append(np.nan)
td2=np.array(td2); ok=np.isfinite(td2)
F2=lambda T: np.exp(np.interp(-np.log(T),-np.log(Tg2[ok]),np.log(td2[ok])))
F3=lambda T: np.exp(np.interp(-np.log(T),-np.log(Tg),np.log(td3)))
F1=lambda T: RS.xi(T)*T
out=[f"m_s = {ms} GeV ({spot}): T_dark at T = 250 MeV {F1(0.25)*1e3:.0f} MeV (relic_and_s.py), {F3(0.25)*1e3:.0f} MeV (method 3)"]
class Stall(Exception): pass
def _alarm(*a): raise Stall()
signal.signal(signal.SIGALRM,_alarm)
def fz(k,F):                       # 60 s budget per freeze-out; a stalled solve is reported, not waited on
    signal.alarm(60)
    try: return RC.freeze(k,F)
    except Stall: return np.nan
    finally: signal.alarm(0)
print(out[0],flush=True)
K=[3.5,5,6,7,8,9,10,12]; mar=[]
for k in K:
    r=fz(k,F3); inj=0.5*2*r/(1+r)**2*k*3e-26/RC.m; mar.append(RC.PLANCK/inj)
    r2=fz(k,F2); inj2=0.5*2*r2/(1+r2)**2*k*3e-26/RC.m
    out.append(f"   sigma v = {k:4.1f} x canonical: r_inf = {r:.2e}, CMB margin {RC.PLANCK/inj:.2f} (method 3); {r2:.2e}, {RC.PLANCK/inj2:.2f} (method 2, s in chemical equilibrium)"); print(out[-1],flush=True)
ok3=np.isfinite(mar); lm=np.log(np.array(mar)[ok3]); K=list(np.array(K)[ok3])
if lm[0]<0<lm[-1]:
    kmin=np.exp(np.interp(0,lm,np.log(K))); lam=np.sqrt(64*np.pi*RC.m**2*kmin*3e-26/RC.GEV2CM3S/np.sqrt(1-ms**2/RC.m**2))
    out.append(f"   CMB bound met for sigma v >= {kmin:.1f} x canonical, lambda_s >= {lam:.4f}")
open(os.path.join(HERE,f'rinf_scan_{ms}.out'),'w').write("\n".join(out)+"\n"); print("\n".join(out))
