import numpy as np, traffic2 as T, newrule3 as A, v1sim as V
G=T.G
data=[(20,1.94,0.12),(30,2.65,0.14),(50,4.51,0.27),(70,5.88,0.45),(80,6.36,0.51),(100,5.7,0.75),(100,6.07,1.24)]
lab=['DESI2 20','DESI2 30','DESI2 50','DESI2 70','DESI2 80','DESI1 100','Deason 100']
def mw(Mb,Mh,tnow=0.54,seed=4):
    S=A.setup_ac(Mb,'disc',2.6,Mh=Mh,c=A.cD(Mh)); r=S['r']
    o=V.run(S,tnow,P=V.prep(S,N=10000,seed=seed,rsamp=3.0)); rw=o['rw']
    r3=3*S['R200']; outer=np.where(r>r3,S['Mdm']-np.interp(r3,r,S['Mdm']),0.0)
    Mphw=np.interp(rw,r,S['Mph']); sh=max(o['D']-Mphw,0)
    Mv1=S['Mb']+np.where(r<rw,S['Mph'],Mphw+sh)+np.interp(r,o['grid'],o['Msurv'],right=o['Msurv'][-1])+outer
    return S,Mv1,rw,sh
print('Mb     M200     wall  layer | model  M(<r)/1e11 at 20,30,50,70,80,100,150,200 | chi2 vs 7 points')
for Mb in [7e10,9e10]:
    for Mh in [1.0e12,1.2e12,1.5e12]:
        S,Mv1,rw,sh=mw(Mb,Mh); r=S['r']
        Mlc=S['Mb']+S['Mdm']
        for nm,M in [('TC',S['Mtc']),('V1',Mv1),('LCDM',Mlc)]:
            if nm=='TC' and Mh!=1.0e12: continue
            vals=[np.interp(x,r,M)/1e11 for x in (20,30,50,70,80,100,150,200)]
            chi=sum(((np.interp(x,r,M)/1e11-m)/e)**2 for x,m,e in data)
            print('%.0e %s %4.0f %.1e | %-4s %s | %6.1f'%(Mb,'%.1e'%Mh if nm!='TC' else '  -    ',rw if nm=='V1' else 0,sh if nm=='V1' else 0,nm,' '.join('%5.2f'%v for v in vals),chi))
