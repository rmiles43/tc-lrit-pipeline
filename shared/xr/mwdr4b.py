import numpy as np, traffic2 as T, mwshape as W, glens as GL, mwdr4 as P
G=T.G; P.setlaw(0.862); t=GL.tL(0.039)
X=np.array([40,60,80,100,120,150,200]); res={'V1':[],'LCDM':[]}
for Md in [7.5e10,8.0e10,8.5e10]:
    pr=((Md-8.0e10)/0.5e10)**2
    for Mh in np.arange(0.9e12,1.61e12,0.1e12):
        S=W.build(Md,Mh,W.cD(Mh)); M,rw=W.v1mass(S,t=t); r=S['r']
        res['V1'].append((W.chi(M,r,pr),Md,Mh,rw,M,r))
        for c in [8,10,12,14,16]:
            S2=W.build(Md,Mh,c,ac=False); M2=S2['Mb']+S2['Mdm']; res['LCDM'].append((W.chi(M2,S2['r'],pr),Md,Mh,c,M2,S2['r']))
for k in res:
    L=sorted(res[k],key=lambda x:x[0]); best=L[0][0]; ok=[x for x in L if x[0]<best+4]
    print('== %s: best chi2 %.1f (Md %.1e M200 %.2e %s), %d models within dchi2<4'%(k,best,L[0][1],L[0][2],('wall %.0f'%L[0][3]) if k=='V1' else 'c=%d'%L[0][3],len(ok)))
    vcs=np.array([P.vc(x[4],x[5],X) for x in ok]); Ms=np.array([P.table(x[4],x[5]) for x in ok])
    sl=np.array([np.gradient(np.log(P.vc(x[4],x[5],X)),np.log(X)) for x in ok])
    rat=np.array([np.interp(100,x[5],x[4])/np.interp(50,x[5],x[4]) for x in ok])
    print('   M100/M50 %.2f-%.2f'%(rat.min(),rat.max()))
    print('   M(<r)/1e11 r=%s: %s'%(list(P.R),' '.join('%.2f-%.2f'%(a,b) for a,b in zip(Ms.min(0),Ms.max(0)))))
    print('   v_c r=%s: %s'%(list(X),' '.join('%.0f-%.0f'%(a,b) for a,b in zip(vcs.min(0),vcs.max(0)))))
    print('   dln vc/dln r r=%s: %s'%(list(X),' '.join('%+.2f..%+.2f'%(a,b) for a,b in zip(sl.min(0),sl.max(0)))))
    if k=='V1': print('   wall %.0f-%.0f kpc'%(min(x[3] for x in ok),max(x[3] for x in ok)))
for k in res:
    L=sorted(res[k],key=lambda x:x[0]); ok=[x for x in L if x[0]<L[0][0]+4]
    q=np.array([P.vc(x[4],x[5],np.array([120.]))[0]/P.vc(x[4],x[5],np.array([60.]))[0] for x in ok])
    q2=np.array([P.vc(x[4],x[5],np.array([50.]))[0]/P.vc(x[4],x[5],np.array([30.]))[0] for x in ok])
    print('%s: v(120)/v(60) %.3f-%.3f ; v(50)/v(30) %.3f-%.3f'%(k,q.min(),q.max(),q2.min(),q2.max()))
