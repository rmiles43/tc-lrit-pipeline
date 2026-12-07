import jam, numpy as np
A={l.split()[0]:l.split()[1:] for l in open('aniso.txt') if not l.startswith('#') and l.strip()}
T15={l.split()[0]:l.split()[1:] for l in open('p15.txt') if not l.startswith('#') and l.strip()}
def qlum(n):
    m=np.loadtxt(jam.MROOT+'mge_%s.txt'%n,skiprows=1,ndmin=2); return np.sum(m[:,0]*m[:,1]**2*m[:,2]**2)/np.sum(m[:,0]*m[:,1]**2*m[:,2])
sel=[]
for n in jam.P20:
    a=A.get(n); 
    if a is None or a[0]=='----': continue
    inc,bz,kap,qual=float(a[0]),float(a[1]),float(a[2]),int(a[3])
    if inc>60 and qual>0: sel.append((n,bz,qlum(n),float(jam.P1[n][2]),float(T15[n][4])))
print('OK-anisotropy galaxies:',len(sel))
gal={n:jam.load(n) for n,*_ in sel}
gal={k:v for k,v in gal.items() if len(v['Rb'])>=4}
sel=[s for s in sel if s[0] in gal]
# validation: Newtonian Upsilon with own beta vs (M/L)_JAM
d=[jam.fit(gal[n],jam.make_law('N'),bz)[1]-mlj for n,bz,q,T,mlj in sel]
print('validation: my Newtonian logU - logML_JAM: median %+.3f, rms %.3f'%(np.median(d),np.std(d)))
np.save('sel.npy',np.array(sel,dtype=object))
Ls=np.round(np.arange(0.3,2.21,0.1),2)
def scan(sub,dbeta=0.0,label=''):
    c=np.array([[jam.fit(gal[n],jam.make_law('PL',L),bz+dbeta)[0] for (n,bz,*_ ) in sub] for L in Ls])
    ctc=np.array([jam.fit(gal[n],jam.make_law('TC'),bz+dbeta)[0] for (n,bz,*_ ) in sub])
    tot=c.sum(1); dof=sum(len(gal[s[0]]['Rb'])-1 for s in sub); sc=max(tot.min()/dof,1)
    i=tot.argmin(); j=slice(max(i-3,0),i+4); p=np.polyfit(Ls[j],tot[j],2); Lb=-p[1]/2/p[0]; e=np.sqrt(sc/p[0])
    rng=np.random.default_rng(2); bs=[Ls[c[:,rng.integers(0,len(sub),len(sub))].sum(1).argmin()] for _ in range(500)]
    k0=np.argmin(abs(Ls-0.7)); k1=np.argmin(abs(Ls-1.3))
    print('%-34s N=%3d chi2/dof=%.2f best %.2f +- %.2f  boot16-84 %.1f-%.1f | dchi2 (scaled) 0.657: %.1f  1.33: %.1f  TC: %.1f'%(label,len(sub),sc,Lb,e,*np.percentile(bs,[16,84]),(tot[k0]-tot.min())/sc,(tot[k1]-tot.min())/sc,(ctc.sum()-tot.min())/sc))
    return c
round_=[s for s in sel if s[2]>0.75]; E=[s for s in sel if s[3]<-3.5]
for db in [0.0,-0.1,0.1]:
    scan(round_,db,'round (q>0.75), beta_own%+.1f'%db)
scan(E,0,'E (T<-3.5), beta_own'); scan(sel,0,'all OK, beta_own')
