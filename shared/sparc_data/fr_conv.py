import numpy as np, fieldratio as F, sys
s=open('fieldratio.py').read()
for n in ['DDO064','DDO154','NGC2403','UGC02953']:
    try: o=F.build(n)
    except Exception as e: print(n,e); continue
    r=o[1]; rd,qm,al=o[2][0.9]; print(n,'r',np.round(r[:5],2),'qum/alg',np.round((qm/al)[:5],3),'round/alg',np.round((rd/al)[:5],3))
