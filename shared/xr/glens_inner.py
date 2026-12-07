import numpy as np, glens as GL, v1sim as V
Rin=np.array([30,50,80,120,180,250,350]); 
def prof(M,S,R): return GL.dsig(S['r'],M,R)
out={}
for fb in [0.035,0.005]:
    S=GL.halo(2e13,fb); P=V.prep(S,N=10000,seed=5,rsamp=3.0); r=S['r']; r3=3*S['R200']
    outer=np.where(r>r3,S['Mdm']-np.interp(r3,r,S['Mdm']),0.0)
    rich=prof(S['Mnfw'],S,Rin); lc=prof(S['Mb']+S['Mdm'],S,Rin); inst=prof(S['Mb']+S['Mph'],S,Rin)
    print('fb=%.3f  R(kpc):        '%fb+' '.join('%5d'%x for x in Rin))
    print('   LCDM (no conversion)  '+' '.join('%5.2f'%x for x in lc/rich))
    print('   instant TC (paper)    '+' '.join('%5.2f'%x for x in inst/rich))
    for zT in [0.043,0.065]:
        for z in [0.02,0.03,0.04]:
            if z>=zT: continue
            t=GL.tL(zT)-GL.tL(z); o=V.run(S,t,P=P,steps=60); rw=o['rw']
            Mphw=np.interp(rw,r,S['Mph']); sh=max(o['D']-Mphw,0)
            M=S['Mb']+np.where(r<rw,S['Mph'],Mphw+sh)+np.interp(r,o['grid'],o['Msurv'],right=o['Msurv'][-1])+outer
            pr=prof(M,S,Rin)/rich; out[(fb,zT,z)]=pr
            print('   V1 zT=%.3f z=%.2f wall=%3.0f '%(zT,z,rw)+' '.join('%5.2f'%x for x in pr))
np.save('glens_inner.npy',np.array([out],dtype=object),allow_pickle=True)
