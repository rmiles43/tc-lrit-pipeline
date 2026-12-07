import numpy as np
G=4.30091e-6; aD=0.9e-10/(1e6/3.0857e19); h=0.674
Z=lambda D:1+D+D**6/729; Dg=np.logspace(-6,4,100001); X=Dg-Dg/Z(Dg); law=lambda gN: aD*np.interp(gN/aD,X,Dg)
Mb3=lambda M,Re,r: M*(r/(r+0.551*Re))**2
def moster(Mh):  # Moster+13 z=0 SHMR (Chabrier/Kroupa M*)
    M1=10**11.59; N=0.0351; b=1.376; g=0.608
    return 2*N*Mh/((Mh/M1)**-b+(Mh/M1)**g)
lMh=np.linspace(10.5,15.5,2001); lMs=np.log10(moster(10**lMh))
Mh_of=lambda Ms: 10**np.interp(np.log10(Ms),lMs,lMh)
rho_c=277.5*h**2   # Msun/kpc^3 *1e0  (277.5 h^2 Msun/kpc^3)
def nfw_enc(Mh,r):
    c=10**(0.905-0.101*np.log10(Mh*h/1e12))   # Dutton-Maccio 2014 c200
    R200=(3*Mh/(4*np.pi*200*rho_c))**(1/3); rs=R200/c
    m=lambda x: np.log(1+x)-x/(1+x)
    return Mh*m(r/rs)/m(c)
rows=[l.split() for l in open('sluggs.txt')]
grp={'NGC1407','NGC4486','NGC4472','NGC1399','NGC5846','NGC4649','NGC4374','NGC1316','NGC4636','NGC4365'}
ref=3.30; phot={'NGC4649':0.4*(ref-3.11),'NGC4486':0.4*(ref-2.93),'NGC4374':0.4*(ref-2.89),'NGC4365':0.4*(ref-2.89)}
sp=np.mean(list(phot.values()))
for n in ['NGC1407','NGC5846']: phot[n]=sp
for n in ['NGC1399','NGC1316','NGC4636','NGC4472']: phot[n]=0.11
xr={'NGC1399':13.2,'NGC1407':21.6,'NGC4472':14.1,'NGC4486':15.7,'NGC4649':16.4,'NGC5846':12.5}
for dIMF in [0.0,0.15]:
  print('stellar M/L: Kroupa%+.2f dex (ΛCDM halo from Moster SHMR on Kroupa M*), deep-photometry corrected'%dIMF)
  print(' galaxy   class  logM*   logMh  | 5Re: obs/TC  obs/ΛCDM | 25kpc X-ray: obs/TC obs/ΛCDM')
  out={'c':[],'n':[]}
  for nme,D,Re,lm,Mt,eM in rows:
    Re=float(Re); Ms0=10**(float(lm)+phot.get(nme,0)); Ms=Ms0*10**dIMF; Mh=Mh_of(Ms0)
    r=5*Re; Mtc=law(G*Mb3(Ms,Re,r)/r**2)*r**2/G; Mlc=Mb3(Ms,Re,r)+nfw_enc(Mh,r)*(1-0.157)  # DM part
    a=float(Mt)*1e11/Mtc; b=float(Mt)*1e11/Mlc
    s='%-8s %-5s %.2f  %.2f  |   %.2f     %.2f'%(nme,'cen' if nme in grp else 'non',np.log10(Ms),np.log10(Mh),a,b)
    if nme in xr:
        r2=25.; Mtc2=law(G*Mb3(Ms,Re,r2)/r2**2)*r2**2/G; Mlc2=Mb3(Ms,Re,r2)+nfw_enc(Mh,r2)*(1-0.157)
        s+='   |   %.2f   %.2f'%(xr[nme]*1e11/Mtc2,xr[nme]*1e11/Mlc2)
    out['c' if nme in grp else 'n'].append((np.log10(a),np.log10(b)))
    if nme in grp or dIMF==0.15: pass
    print(' '+s) if nme in grp else None
  for k,l in [('c','centrals (10)'),('n','non-centrals (22)')]:
    v=np.array(out[k]); print('  %-18s median log(obs/TC) %+.2f  median log(obs/ΛCDM) %+.2f  scatter %.2f / %.2f'%(l,np.median(v[:,0]),np.median(v[:,1]),np.std(v[:,0]),np.std(v[:,1])))
