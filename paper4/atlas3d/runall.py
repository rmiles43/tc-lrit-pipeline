import jam, numpy as np, sys
laws={'N':jam.make_law('N'),'TC':jam.make_law('TC')}
for L in [0.657,1.0,1.33,1.71]: laws['P%.2f'%L if L!=0.657 else 'P0.66']=jam.make_law('PL',L)
names=list(jam.P20)
res=[]
for n in names:
    try: g=jam.load(n)
    except Exception as e: print('skip',n,e); continue
    if len(g['Rb'])<4: print('few',n); continue
    row=[n,len(g['Rb'])]
    for beta in [0.0,0.2]:
        for k,L in laws.items():
            c,lu=jam.fit(g,L,beta); row+= [c,lu]
    # fixed Upsilon: SPS Chabrier and Salpeter, beta=0
    ls=float(jam.P20[n][3])
    for off in [-0.215,0.0]:
        for k in ['N','TC','P0.66','P1.00','P1.33']:
            kk={'P0.66':'P0.66'}.get(k,k); L=laws['P0.66' if k=='P0.66' else k] if k in laws else laws['P0.66']
            c,rat=jam.chi_fixed(g,L,ls+off); row+=[rat]
    res.append(row)
np.save('jamres.npy',np.array(res,dtype=object)); print(len(res))
