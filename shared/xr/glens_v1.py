import numpy as np, glens as GL, v1sim as V, traffic2 as T
zs=[0.02,0.025,0.03,0.035,0.04,0.045,0.05]
res={}
for fb in [0.035,0.005]:
    S=GL.halo(2e13,fb); P=V.prep(S,N=10000,seed=5,rsamp=3.0); r3=3*S['R200']; outer=np.where(S['r']>r3,S['Mdm']-np.interp(r3,S['r'],S['Mdm']),0.0)
    inst,_=GL.ratio(S['Mb']+S['Mph'],S)
    nocv,_=GL.ratio(S['Mb']+S['Mdm'],S); print('no-conversion ratio (check, should be ~0.88): %.2f'%nocv)
    lcdm_poor=None
    for zT in [0.043,0.065]:
        row=[]
        for z in zs:
            if z>=zT: row.append((z,np.nan,np.nan,1.0)); continue
            t=GL.tL(zT)-GL.tL(z)
            o=V.run(S,t,P=P,steps=60)
            r=S['r']; rw=o['rw']
            Mphw=np.interp(rw,r,S['Mph']); shell=max(o['D']-Mphw,0.0)
            M=S['Mb']+np.where(r<rw,S['Mph'],Mphw+shell)+np.interp(r,o['grid'],o['Msurv'],right=o['Msurv'][-1])+outer
            rr,prof=GL.ratio(M,S)
            row.append((z,t,rw,rr)); print('      [z=%.3f wall layer %.2e = %.0f%% of droplets dissolved]'%(z,shell,100*shell/max(o['D'],1)))
        res[(fb,zT)]=row
        print('fb=%.3f zT=%.3f (instant-conversion ratio %.2f; pre-switch ratio = LCDM ~0.9):'%(fb,zT,inst))
        for z,t,rw,rr in row:
            print('   z=%.3f  t_since=%s  wall=%s  ratio(V1)=%s'%(z,'%.2f Gyr'%t if t==t else '  pre  ',('%5.0f kpc'%rw) if rw==rw else '   -     ',('%.2f'%rr) if t==t else 'LCDM'))
np.save('glens_v1.npy',np.array([res],dtype=object),allow_pickle=True)
