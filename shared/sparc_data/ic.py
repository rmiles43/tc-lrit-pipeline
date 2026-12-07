import numpy as np
def load(f): o=np.load(f,allow_pickle=True); return np.array([r[1] if len(r)==3 else r[2] for r in o],float), np.array([r[-1] for r in o],float)
print("== SPARC, 153 galaxies, 3168 points; chi2 includes the nuisance priors (Y, D, i; c-M; SHMR)")
for fl in ('0','5'):
    rows=[("TC adopted law (a0 = 0.862 fixed, cap 0.8 global)",f"tcmarg_0.862_f{fl}.npy",3,0,1),
          ("NFW, M200 and c free",f"nfw_free_f{fl}.npy",3,2,0),
          ("NFW, c-M prior",f"nfw_cM_f{fl}.npy",3,2,0),
          ("NFW, SHMR + c-M priors",f"nfw_shmr_f{fl}.npy",3,2,0)]
    print(f" floor {fl} km/s")
    base=None
    for lab,f,knuis,khalo,kglob in rows:
        try: c,N=load(f)
        except Exception as e: print('  missing',f); continue
        if len(c)!=153: pass
        lnN=np.log(N); Ntot=N.sum()
        # convention A: every free parameter counted
        kA=(knuis+khalo)*len(c)+kglob; aicA=c.sum()+2*kA; bicA=c.sum()+(knuis+khalo)*lnN.sum()+kglob*np.log(Ntot)
        # convention B: prior-tied halo parameters count only via their global relation (c-M: 2, SHMR: 4)
        tied={'NFW, c-M prior':(1,2),'NFW, SHMR + c-M priors':(0,6)}.get(lab,(khalo,0))
        kB=(knuis+tied[0])*len(c)+kglob+tied[1]; aicB=c.sum()+2*kB; bicB=c.sum()+(knuis+tied[0])*lnN.sum()+(kglob+tied[1])*np.log(Ntot)
        print(f"  {lab:50s} chi2={c.sum():8.0f}  k_A={kA:4d} AIC_A={aicA:8.0f} BIC_A={bicA:8.0f} | k_B={kB:4d} AIC_B={aicB:8.0f} BIC_B={bicB:8.0f}")
def ic(chi,k,N): return chi+2*k, chi+k*np.log(N)
print("== Milky Way enclosed mass, 10 points (Md prior included), a0 = 0.862")
for lab,chi,k in (("TC alone (Md)",21.3,1),("TC + wall, entry rule (Md, M200)",14.0,2),("LCDM NFW (Md, M200, c)",7.7,3)):
    a,b=ic(chi,k,10); print(f"  {lab:36s} chi2={chi:5.1f} k={k} AIC={a:5.1f} BIC={b:5.1f}")
print("== Milky Way + satellites, 13 points (A: published; B: LMC-corrected), a0 = 0.862, Md fixed")
for lab,chis,k in (("TC alone",(27.9,54.9),0),("TC + wall (M200)",(23.7,25.5),1),("LCDM NFW (M200, c)",(8.6,15.7),2)):
    out=[ic(c,k,13) for c in chis]
    print(f"  {lab:22s} chi2={chis[0]:5.1f}/{chis[1]:5.1f} k={k} AIC={out[0][0]:5.1f}/{out[1][0]:5.1f} BIC={out[0][1]:5.1f}/{out[1][1]:5.1f}")
# look-elsewhere estimates for Section 7.5
p=np.log(5.90/4.83)/np.log(8.3); print("== look-elsewhere: P(one of 13 log-uniform units within +-10% of 5.364 over range 1.0-8.3) =",round(1-(1-p)**13,2))
pp=2*0.002/np.log(10); print("   P(some plate/QCD pair within 0.2%), ~50 pairs over a decade:",round(1-(1-pp)**50,3))
p6=np.log(1.12)/np.log(10)*2; print("   ln Z(D0)=6 vs 5.364 (12%): single-comparison chance over a decade",round(p6,2))
