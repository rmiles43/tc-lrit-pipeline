import slacs, jam, numpy as np
rows=[l.split() for l in open('slacs.txt')]
Ls=np.concatenate([[0.0],np.round(np.arange(0.4,6.01,0.4),2)])
laws=[jam.make_law('TC')]+[jam.make_law('PL',L) for L in Ls[1:]]
ds=np.arange(-0.3,0.61,0.03)
out=[]
for r in rows:
    name,Re,sig,lc,ls,fc,fs,gam,outl=r; Re=float(Re); sig=float(sig); lc=float(lc); fc=float(fc)
    M2obs=10**lc*0.320/(1-fc)
    C=np.zeros((len(Ls),len(ds)))
    for i,law in enumerate(laws):
        for j,d in enumerate(ds):
            M2,s=slacs.predict(10**(lc+d),Re,law)
            C[i,j]=((np.log10(M2/M2obs))/0.025)**2+((np.log10(s/sig))/0.025)**2
    out.append((name,C,int(outl),lc,Re,sig,float(gam)))
np.save('slacs_grid.npy',np.array(out,dtype=object),allow_pickle=True); np.save('slacs_axes.npy',np.array([Ls,ds],dtype=object),allow_pickle=True)
print('done')
