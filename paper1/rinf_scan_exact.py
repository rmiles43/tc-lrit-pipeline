"""Paper I, round 19c: r_inf for m_s = 2 GeV with the dark temperature solved exactly at every step (rinf_check.freeze3),
where the interpolated-map solver stalls above ~10 x canonical; the minimum sigma v for the CMB; and the check of the
interpolated map (freeze) against freeze3 at four points. Writes rinf_scan_2.0_exact.out."""
import numpy as np, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import rinf_check as RC
out=[]; ms=2.0; Tg,td=np.load(os.path.join(HERE,'td3_2.0.npy')); K=[];M=[]
for k in (9,10,11,12,13,14,16):
    r=RC.freeze3(k,ms,Tg,td); mg=RC.PLANCK/(0.5*2*r/(1+r)**2*k*3e-26/RC.m); K.append(k); M.append(mg)
    out.append(f"m_s = 2 GeV, sigma v = {k} x canonical (exact T_dark): r_inf = {r:.3e}, CMB margin {mg:.2f}")
kmin=np.exp(np.interp(0,np.log(M),np.log(K))); lam=np.sqrt(64*np.pi*RC.m**2*kmin*3e-26/RC.GEV2CM3S/np.sqrt(1-ms**2/RC.m**2))
out.append(f"CMB bound met for sigma v >= {kmin:.1f} x canonical, lambda_s >= {lam:.4f}")
for m_s,k in ((0.5,7),(0.5,12),(1.0,9),(2.0,9)):
    Tg2,td2=np.load(os.path.join(HERE,f'td3_{m_s}.npy')); F=lambda T: np.exp(np.interp(-np.log(T),-np.log(Tg2),np.log(td2)))
    out.append(f"check m_s = {m_s}, {k} x canonical: interpolated map {RC.freeze(k,F):.4e}, exact T_dark {RC.freeze3(k,m_s,Tg2,td2):.4e}")
open(os.path.join(HERE,'rinf_scan_2.0_exact.out'),'w').write("\n".join(out)+"\n"); print("\n".join(out))
