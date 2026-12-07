import numpy as np, traffic2 as T
G=T.G
def run(Mb,kind,size,Mh,c,rconv=None,label='',radii=(8,25,50,100),outer=(150,200,300)):
    S=T.setup(Mb,kind,size,Mh=Mh,c=c); r=S['r']
    # local budget: wall stops where frozen phantom M_ph(<r) reaches droplets swept M_drop(<r)
    d=S['Mph']-S['Mdm']; k=np.where((d[:-1]<0)&(d[1:]>=0))[0]; rb_loc=r[k[0]] if len(k) else r[-1]
    rc=min(rb_loc, rconv) if rconv else rb_loc
    # global (paper) r_b: M_ph(<r) = fc*Mh
    kg=np.where(S['Mph']>=T.fc*Mh)[0]; rb_glob=r[kg[0]] if len(kg) else np.nan
    grid,Msurv,Mconv=T.survivors(S,rc)
    Mph_f=lambda x: np.interp(min(x,rc),r,S['Mph'])
    print('%s  r_b(paper, global)=%.0f kpc   r_b(local rule)=%.0f kpc   r_conv used=%.0f kpc   R200=%.0f'%(label,rb_glob,rb_loc,rc,S['R200']))
    for x in radii:
        Mtc=np.interp(x,r,S['Mtc']); ms=np.interp(x,grid,Msurv)
        print('   r=%4d kpc: TC mass %.2e, surviving droplets %.2e  -> M/M_TC = %.3f (%+.3f dex)'%(x,Mtc,ms,(Mtc+ms)/Mtc,np.log10((Mtc+ms)/Mtc)))
    for x in outer:
        Mb_=np.interp(x,r,S['Mb']); Mnew=Mb_+Mph_f(x)+np.interp(x,grid,Msurv); Mlc=Mb_+np.interp(x,r,S['Mdm'])
        Mkep_paper=Mb_+min(np.interp(x,r,S['Mph']),T.fc*Mh)
        v=lambda M: np.sqrt(G*M/x)
        print('   r=%4d kpc: v_new=%3.0f  v_paper(TC->Keplerian)=%3.0f  v_TC=%3.0f  v_LCDM=%3.0f km/s'%(x,v(Mnew),v(Mkep_paper),v(np.interp(x,r,S['Mtc'])),v(Mlc)))
    return S,grid,Msurv,rc
if __name__=='__main__':
    run(7e10,'disc',2.6,1e12,10,label='Milky Way (paper halo)')
