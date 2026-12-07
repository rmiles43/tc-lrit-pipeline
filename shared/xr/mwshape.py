import numpy as np, traffic2 as T, v1sim as V
from scipy.optimize import brentq
G=T.G
data=[(20,1.94,0.12,'DESI2'),(30,2.65,0.14,'DESI2'),(50,4.51,0.27,'DESI2'),(70,5.88,0.45,'DESI2'),(80,6.36,0.51,'DESI2'),
      (50,4.1,1.34,'Bird BHB'),(70,4.3,1.13,'Bird KG'),(100,5.7,0.75,'DESI1'),(100,6.07,1.24,'Deason'),(100,6.9,0.45,'H3')]
def build(Md,Mh,c,ac=True,hot=3.8e9):
    S=T.setup(Md,'disc',2.6,Mh=Mh,c=c); r=S['r']
    Mhot=hot*np.minimum(r/50.,5.0)**1.5            # beta=0.5 hot halo (Miller & Bregman 2015), flat beyond 250 kpc
    S['Mb']=S['Mb']+Mhot
    if ac:
        Mdm=S['Mdm']; Mtot_i=Mdm/T.fc
        rf=np.array([brentq(lambda x: x*(np.interp(x,r,S['Mb'])+np.interp(ri,r,Mdm))-ri*np.interp(ri,r,Mtot_i),1e-5,ri*5+1) for ri in r])
        S['Mdm']=np.interp(r,rf,Mdm)
    S['Mtc']=T.law(G*S['Mb']/r**2)*r**2/G; S['Mph']=S['Mtc']-S['Mb']; return S
def v1mass(S,t=0.54,seed=4):
    r=S['r']; o=V.run(S,t,P=V.prep(S,N=10000,seed=seed,rsamp=3.0)); rw=o['rw']
    r3=3*S['R200']; outer=np.where(r>r3,S['Mdm']-np.interp(r3,r,S['Mdm']),0.0)
    Mphw=np.interp(rw,r,S['Mph']); sh=max(o['D']-Mphw,0)
    return S['Mb']+np.where(r<rw,S['Mph'],Mphw+sh)+np.interp(r,o['grid'],o['Msurv'],right=o['Msurv'][-1])+outer, rw
def chi(M,r,prior=0.0): return sum(((np.interp(x,r,M)/1e11-m)/e)**2 for x,m,e,_ in data)+prior
cD=lambda Mh: 10**(0.905-0.101*np.log10(Mh*0.674/1e12))
if __name__=='__main__':
    res={}
    for Md in [6.0e10,6.5e10,7.0e10]:
        pr=((Md-6.5e10)/0.5e10)**2
        S=build(Md,1e12,10,ac=False); res.setdefault('TC',[]).append((chi(S['Mtc'],S['r'],pr),Md,None,None,S['Mtc'],S['r']))
        for Mh in [0.8e12,0.9e12,1.0e12,1.1e12,1.2e12,1.35e12,1.5e12]:
            S=build(Md,Mh,cD(Mh)); M,rw=v1mass(S); res.setdefault('V1',[]).append((chi(M,S['r'],pr),Md,Mh,rw,M,S['r']))
            for c in [6,8,10,12,15,18]:
                S2=build(Md,Mh,c,ac=False); M2=S2['Mb']+S2['Mdm']/T.fc*(1-0.0)
                M2=S2['Mb']+S2['Mdm']    # droplets (=Ωc/Ωm of halo) + measured baryons
                res.setdefault('LCDM',[]).append((chi(M2,S2['r'],pr),Md,Mh,c,M2,S2['r']))
    print('Baryons fixed by data: stars+cold 6.5 +- 0.5 e10 (prior), hot halo 3.8e9 within 50 kpc (beta=0.5)')
    print('data: 10 points (DESI2 x5, Bird x2, 100 kpc x3)')
    for k in ['TC','V1','LCDM']:
        b=min(res[k],key=lambda x:x[0]); M,r=b[4],b[5]
        rat=np.interp(100,r,M)/np.interp(50,r,M)
        print('%-5s chi2=%5.1f  Md=%.1e %s | M(<r)/1e11 at 50,70,80,100,150: %s | M100/M50=%.2f | v_c 50/80/100/150: %s'%(k,b[0],b[1],
              ('M200=%.2e'%b[2])+(' wall=%.0f'%b[3] if k=='V1' else (' c=%d'%b[3] if k=='LCDM' else '')) if b[2] else '',
              ' '.join('%.2f'%(np.interp(x,r,M)/1e11) for x in (50,70,80,100,150)),rat,' '.join('%3.0f'%np.sqrt(G*np.interp(x,r,M)/x) for x in (50,80,100,150))))
    d100=np.array([5.7,6.07,6.9]); e100=np.array([0.75,1.24,0.45]); w=1/e100**2; m100=np.sum(w*d100)/w.sum()
    print('data: weighted M(<100)=%.2f +- %.2f (scatter between surveys %.2f); M100/M50 = %.2f +- %.2f'%(m100,1/np.sqrt(w.sum()),np.std(d100),m100/4.51,np.hypot(1/np.sqrt(w.sum())/4.51,m100*0.27/4.51**2)))
