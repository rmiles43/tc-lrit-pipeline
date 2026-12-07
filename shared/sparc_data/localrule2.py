import numpy as np, localrule as L, os
Ys=[0.25,0.35,0.5,0.7,1.0]
names=[n for n in sorted(L.info) if os.path.exists('rot/%s_rotmod.dat'%n)]
res=[]
for n in names:
    best={'tc':(1e99,None),'new':(1e99,None)}
    for Y in Ys:
        try: o=L.galaxy(n,Yd=Y,N=6000)
        except Exception: continue
        lp=((np.log10(Y/0.5))/0.1)**2          # same 0.1 dex prior as earlier SPARC fits
        if o['c_tc']+lp<best['tc'][0]: best['tc']=(o['c_tc']+lp,Y)
        if o['c_new']+lp<best['new'][0]: best['new']=(o['c_new']+lp,Y,o['rb'],o['Rlast'],o['dlv'])
    res.append((n,best))
np.save('localrule2.npy',np.array(res,dtype=object),allow_pickle=True)
ct=sum(b['tc'][0] for n,b in res); cn=sum(b['new'][0] for n,b in res)
w=sum(b['new'][0]>b['tc'][0]+1 for n,b in res); bt=sum(b['new'][0]<b['tc'][0]-1 for n,b in res)
ins=[(n,b) for n,b in res if b['new'][2]<b['new'][3]]
print('Upsilon free (5-point grid, 0.1 dex prior): total chi2 TC %.0f  local rule %.0f  delta %+.0f ; worse/better (|d|>1): %d/%d'%(ct,cn,cn-ct,w,bt))
print('galaxies with r_b inside data: %d ; their delta chi2 %+.0f'%(len(ins),sum(b['new'][0]-b['tc'][0] for n,b in ins)))
d=sorted(((b['new'][0]-b['tc'][0],n,b['new'][2],b['new'][3]) for n,b in res))
print('most improved:',[('%s %+.0f rb=%.0f/Rl=%.0f'%(n,x,rb,rl)) for x,n,rb,rl in d[:5]])
print('most worsened:',[('%s %+.0f rb=%.0f/Rl=%.0f'%(n,x,rb,rl)) for x,n,rb,rl in d[-5:]])
