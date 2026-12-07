import numpy as np, traffic2 as T, newrule3 as A
rng=np.random.default_rng(7)
print('SPARC-like discs: Moster SHMR halos (0.15 dex scatter), D&M c (0.11 dex), Blumenthal contraction')
print(' Mb      Rd   | median r_b  | traffic dlog M at 5Rd, 10Rd (median, 16-84)    | dlog v at 10Rd')
for Mb,Rd in [(1e8,0.8),(1e9,1.5),(1e10,2.8),(1e11,5.0)]:
    res=[]
    for i in range(8):
        Mh=T.Mh_of(Mb*0.85)*10**rng.normal(0,0.15); c=A.cD(Mh)*10**rng.normal(0,0.11)
        o=A.run_ac(Mb,'disc',Rd,Mh,c,radii=(5*Rd,10*Rd))
        f5,f10=[f for x,f in o['in']]
        res.append((o['rb'],np.log10(1+f5),np.log10(1+f10)))
    a=np.array(res)
    print(' %.0e %4.1f |  %5.0f kpc  | %+.3f (%+.3f..%+.3f)   %+.3f (%+.3f..%+.3f) | %+.3f'%(Mb,Rd,np.median(a[:,0]),np.median(a[:,1]),*np.percentile(a[:,1],[16,84]),np.median(a[:,2]),*np.percentile(a[:,2],[16,84]),np.median(a[:,2])/2))
