import ajam, jam, numpy as np
A=ajam.A
names=[n for n in jam.P20 if n in A and A[n][0]!='----' and float(A[n][0])>60 and int(A[n][3])>0]
Ls=np.round(np.arange(0.2,3.01,0.1),2)
laws=[('N',jam.make_law('N')),('TC',jam.make_law('TC'))]+[('%.1f'%L,jam.make_law('PL',L)) for L in Ls]
out=[]
for n in names:
    g=ajam.setup(ajam.load(n))
    if len(g['Vb'])<8: continue
    row=[n,len(g['Vb'])]
    for k,L in laws:
        c,lu=ajam.fit(g,L); row+=[c,lu]
    for db in (-0.1,0.1):
        gg=dict(g); gg['bz']=g['bz']+db
        for k,L in [laws[1]]+[laws[2+i] for i in range(len(Ls))]:
            row+=[ajam.fit(gg,L)[0]]
    out.append(row)
np.save('ajamres.npy',np.array(out,dtype=object)); np.save('ajamLs.npy',Ls); print(len(out))
