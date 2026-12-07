"""Paper IV, Section 4: matched SPARC comparison, BIC with bulge M/L tied and free, by subsample."""
import numpy as np, os, sys
os.chdir(os.path.join(os.path.dirname(__file__),'..','sparc_data')); sys.path.insert(0,'.')
import marg as M; tab=M.tab
ld=lambda f: {r[0]:(float(r[1]),int(r[2])) for r in np.load(f,allow_pickle=True)}
base={m:ld(f'ic2_{m}_f0.03.npy') for m in ('tc','nfw','shmr')}; fb={m:ld(f'ic3_{m}_b1_a1.0_bulge.npy') for m in ('tc','nfw','shmr')}
k={'tc':3,'nfw':5,'shmr':5}
def bic(m,sel,free):
    t=0
    for n,(c,N) in base[m].items():
        if not sel(n): continue
        kk=k[m]
        if free and n in fb[m]: c=fb[m][n][0]; kk+=1
        t+=c+kk*np.log(N)
    return t
gas=lambda n: 1.33*tab[n]['MHI']/(1.33*tab[n]['MHI']+0.5*tab[n]['L'])>0.7
for lab,sel in (('all',lambda n:True),('gas-dominated',gas),('inc<80',lambda n:tab[n]['inc']<80),('Q=1',lambda n:tab[n]['Q']==1)):
    for free in (False,True):
        print(f"{lab:14s} bulge {'free' if free else 'tied'}: TC-NFW {bic('tc',sel,free)-bic('nfw',sel,free):+.0f}  TC-SHMR {bic('tc',sel,free)-bic('shmr',sel,free):+.0f}")
